"""Optional ``cass`` (coding-agent session search) bridge over an *isolated* projection.

``cass`` indexes agent transcripts it finds under ``$HOME`` into its own data dir.
aitopsy never lets it touch the user's real profile or default index:

* every invocation runs with ``HOME``, ``XDG_DATA_HOME``, ``XDG_CONFIG_HOME`` and
  ``XDG_CACHE_HOME`` (and ``CASS_DATA_DIR``) pointed inside a private staging dir,
  plus ``--db <staging>/index.db`` when the binary advertises that flag;
* the staging dir must not be (or live inside) the user's home root or any default
  ``cass`` data location;
* only records stamped ``sanitized: True`` by the Stage-0 airlock may be projected
  (anything else raises :class:`PolicyBlockedError`);
* search hits are acceleration hints only: they are never a coverage denominator.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.errors import MissingDependencyError, PolicyBlockedError, UsageError

ENV_BINARY = "AITOPSY_CASS_BIN"
PROJECT_NAME = "aitopsy-projection"
Runner = Callable[[Sequence[str], Mapping[str, str], float], subprocess.CompletedProcess[str]]


def _default_runner(argv: Sequence[str], env: Mapping[str, str], timeout: float):
    return subprocess.run(
        list(argv), env=dict(env), capture_output=True, text=True, timeout=timeout, check=False
    )


def find_binary(name: str, env_var: str, env: Mapping[str, str] | None = None) -> str | None:
    environ = os.environ if env is None else env
    override = environ.get(env_var, "").strip()
    if override:
        return override if Path(override).is_file() else None
    return shutil.which(name, path=environ.get("PATH"))


def default_cass_dirs(home: str | os.PathLike[str]) -> tuple[Path, ...]:
    """Default ``cass`` data locations for a profile (all OS variants)."""
    base = Path(home)
    return (
        base / ".local" / "share" / "coding-agent-search",
        base / "Library" / "Application Support" / "coding-agent-search",
        base / "AppData" / "Roaming" / "coding-agent-search",
        base / "AppData" / "Local" / "coding-agent-search",
    )


def probe(env: Mapping[str, str] | None = None, runner: Runner | None = None) -> dict[str, Any]:
    """Availability report for ``doctor``/``probe`` (never raises)."""
    binary = find_binary("cass", ENV_BINARY, env)
    info: dict[str, Any] = {
        "tool": "cass",
        "available": bool(binary),
        "binary": binary,
        "version": None,
    }
    if binary:
        try:
            done = (runner or _default_runner)([binary, "--version"], dict(os.environ), 10.0)
            lines = (done.stdout or done.stderr or "").strip().splitlines()
            info["version"] = lines[0] if lines else None
        except (OSError, subprocess.SubprocessError) as exc:
            info["available"] = False
            info["error"] = str(exc)
    return info


@dataclass(slots=True)
class CassBridge:
    """Run ``cass`` against a private, sanitized projection under ``staging_dir``."""

    staging_dir: Path
    binary: str | None = None
    user_home: Path = field(default_factory=Path.home)
    runner: Runner = _default_runner
    timeout_s: float = 300.0
    _db_flag: bool | None = None

    def __post_init__(self) -> None:
        self.staging_dir = Path(self.staging_dir).absolute()
        self.user_home = Path(self.user_home).absolute()
        self._assert_isolated()

    # -- isolation -------------------------------------------------------------------
    def _assert_isolated(self) -> None:
        staging = Path(os.path.realpath(self.staging_dir))
        home = Path(os.path.realpath(self.user_home))
        if staging == home or home.is_relative_to(staging):
            raise PolicyBlockedError(
                "cass staging dir must not be the user's home (or contain it)",
                details={"reason": "cass_not_isolated"},
            )
        for default in default_cass_dirs(home):
            real = Path(os.path.realpath(default))
            if staging == real or staging.is_relative_to(real) or real.is_relative_to(staging):
                raise PolicyBlockedError(
                    "cass staging dir overlaps the user's default cass index",
                    details={"reason": "cass_default_index"},
                )

    @property
    def fake_home(self) -> Path:
        return self.staging_dir / "home"

    @property
    def db_path(self) -> Path:
        return self.staging_dir / "index.db"

    def environment(self, base: Mapping[str, str] | None = None) -> dict[str, str]:
        source = os.environ if base is None else base
        env = {k: v for k, v in source.items() if k in ("PATH", "LANG", "LC_ALL", "TERM", "TZ")}
        env.update(
            {
                "HOME": str(self.fake_home),
                "USERPROFILE": str(self.fake_home),
                "XDG_DATA_HOME": str(self.staging_dir / "xdg-data"),
                "XDG_CONFIG_HOME": str(self.staging_dir / "xdg-config"),
                "XDG_CACHE_HOME": str(self.staging_dir / "xdg-cache"),
                "CASS_DATA_DIR": str(self.staging_dir / "cass-data"),
                "NO_COLOR": "1",
            }
        )
        return env

    def _require_binary(self) -> str:
        binary = self.binary or find_binary("cass", ENV_BINARY)
        if not binary:
            raise MissingDependencyError(
                "optional 'cass' binary not found on PATH",
                details={"tool": "cass", "remediation": f"install cass or set {ENV_BINARY}"},
            )
        self.binary = binary
        return binary

    def _run(self, args: Sequence[str]) -> subprocess.CompletedProcess[str]:
        binary = self._require_binary()
        for sub in ("home", "xdg-data", "xdg-config", "xdg-cache", "cass-data"):
            (self.staging_dir / sub).mkdir(parents=True, exist_ok=True)
        return self.runner([binary, *args], self.environment(), self.timeout_s)

    def _db_args(self) -> list[str]:
        if self._db_flag is None:
            try:
                done = self._run(["--help"])
                self._db_flag = "--db" in (done.stdout + done.stderr)
            except (OSError, subprocess.SubprocessError):
                self._db_flag = False
        return ["--db", str(self.db_path)] if self._db_flag else []

    # -- projection ------------------------------------------------------------------
    def write_projection(self, conversations: Mapping[str, Iterable[Mapping[str, Any]]]) -> int:
        """Write airlock-sanitized records as Claude-Code-shaped JSONL in the fake home.

        Each record needs ``sanitized: True`` plus ``role`` and ``text``. Returns the
        number of records written.
        """
        root = self.fake_home / ".claude" / "projects" / PROJECT_NAME
        root.mkdir(parents=True, exist_ok=True)
        written = 0
        for conv_id, records in conversations.items():
            if not conv_id or any(c in conv_id for c in "/\\\0") or conv_id.startswith("."):
                raise UsageError(f"invalid projection conversation id: {conv_id!r}")
            lines = []
            for rec in records:
                if rec.get("sanitized") is not True:
                    raise PolicyBlockedError(
                        "refusing to project an unsanitized record into cass (Stage-0 airlock)",
                        details={"reason": "unsanitized_record", "conv_id": conv_id},
                    )
                role = "assistant" if rec.get("role") == "assistant" else "user"
                lines.append(
                    json.dumps(
                        {
                            "type": role,
                            "sessionId": conv_id,
                            "timestamp": rec.get("ts"),
                            "message": {"role": role, "content": str(rec.get("text", ""))},
                        },
                        ensure_ascii=False,
                    )
                )
                written += 1
            (root / f"{conv_id}.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return written

    def index(self) -> subprocess.CompletedProcess[str]:
        return self._run(["index", "--full", *self._db_args()])

    def search(self, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
        """Lexical search over the projection; returns parsed hits (hints only)."""
        done = self._run(["search", query, "--robot", "--limit", str(limit), *self._db_args()])
        if done.returncode != 0:
            raise UsageError(f"cass search failed: {done.stderr.strip()[:500]}")
        try:
            payload = json.loads(done.stdout or "[]")
        except ValueError as exc:
            raise UsageError("cass search did not return JSON") from exc
        hits = payload.get("hits", payload) if isinstance(payload, dict) else payload
        return [h for h in hits if isinstance(h, dict)] if isinstance(hits, list) else []


__all__ = ["ENV_BINARY", "CassBridge", "default_cass_dirs", "find_binary", "probe"]
