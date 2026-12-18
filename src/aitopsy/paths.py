"""Cross-platform resolution of aitopsy state, config, and cache locations.

Precedence (highest first):
    1. explicit CLI flags (``--state-dir`` / ``--config``)
    2. environment (``AITOPSY_STATE_DIR`` / ``AITOPSY_CONFIG`` / ``AITOPSY_CACHE_DIR``)
    3. platform defaults:
       * Linux / WSL / other POSIX: XDG base directories
       * macOS: ``~/Library/Application Support`` and ``~/Library/Caches`` (XDG honored if set)
       * Windows: ``%LOCALAPPDATA%`` for state/cache and ``%APPDATA%`` for config

Every input (environment, platform, home) is injectable so resolution is testable
on any host without touching the real user profile.
"""

from __future__ import annotations

import os
import re
import sys
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

APP_NAME = "aitopsy"
BOARD_FILENAME = "blackboard.sqlite"
CONFIG_FILENAME = "config.toml"

ENV_STATE_DIR = "AITOPSY_STATE_DIR"
ENV_CONFIG = "AITOPSY_CONFIG"
ENV_CACHE_DIR = "AITOPSY_CACHE_DIR"

# Filesystems on which SQLite WAL locking is unreliable.
_WAL_UNSAFE_FSTYPES = frozenset(
    {"9p", "drvfs", "nfs", "nfs4", "cifs", "smbfs", "smb3", "fuse.sshfs"}
)
_WSL_DRIVE_MOUNT = re.compile(r"^/mnt/[a-zA-Z](/|$)")


@dataclass(frozen=True, slots=True)
class AppPaths:
    state_dir: Path
    config_file: Path
    cache_dir: Path

    @property
    def board_path(self) -> Path:
        return self.state_dir / BOARD_FILENAME

    @property
    def objects_dir(self) -> Path:
        return self.state_dir / "objects"

    @property
    def snapshots_dir(self) -> Path:
        return self.cache_dir / "snapshots"

    def ensure(self) -> AppPaths:
        """Create state and cache directories (config is user-owned, never auto-created)."""
        for directory in (self.state_dir, self.cache_dir):
            directory.mkdir(parents=True, exist_ok=True)
        return self

    def to_dict(self) -> dict[str, str]:
        return {
            "state_dir": str(self.state_dir),
            "config_file": str(self.config_file),
            "cache_dir": str(self.cache_dir),
            "board_path": str(self.board_path),
        }


def platform_family(platform: str | None = None) -> str:
    """Normalize ``sys.platform`` into ``windows``, ``macos``, or ``posix``."""
    plat = platform if platform is not None else sys.platform
    if plat.startswith("win") or plat == "cygwin":
        return "windows"
    if plat == "darwin":
        return "macos"
    return "posix"


def is_wsl(env: Mapping[str, str] | None = None, proc_version: str | None = None) -> bool:
    """Detect WSL via ``WSL_DISTRO_NAME``/``WSL_INTEROP`` or the kernel version banner."""
    environ = os.environ if env is None else env
    if environ.get("WSL_DISTRO_NAME") or environ.get("WSL_INTEROP"):
        return True
    if proc_version is None:
        try:
            proc_version = Path("/proc/version").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return False
    return "microsoft" in proc_version.lower()


def is_windows_drive_mount(path: str | os.PathLike[str]) -> bool:
    """True when ``path`` lives on a WSL drvfs drive mount such as ``/mnt/c``."""
    return bool(_WSL_DRIVE_MOUNT.match(Path(path).as_posix()))


def workspace_path(path: str, *, platform: str | None = None) -> Path:
    """Translate a recorded WSL drive path only at the native Windows I/O boundary."""
    if platform_family(platform) == "windows" and _WSL_DRIVE_MOUNT.match(path):
        return Path(f"{path[5]}:/{path[7:]}")
    return Path(path)


def wal_unsafe_reason(path: str | os.PathLike[str], fstype: str | None = None) -> str | None:
    """Return a human reason when ``path`` is unsafe for the WAL blackboard, else ``None``."""
    if fstype is not None and fstype.lower() in _WAL_UNSAFE_FSTYPES:
        return f"filesystem type {fstype!r} does not provide reliable SQLite WAL locking"
    if is_windows_drive_mount(path):
        return "path is on a WSL drvfs/9P Windows drive mount; place the blackboard on native ext4"
    return None


def _home(env: Mapping[str, str], home: Path | None, family: str) -> Path:
    if home is not None:
        return home
    key = "USERPROFILE" if family == "windows" else "HOME"
    value = env.get(key)
    return Path(value) if value else Path.home()


def _from_env(env: Mapping[str, str], key: str) -> Path | None:
    value = env.get(key, "").strip()
    return Path(value).expanduser() if value else None


def default_dirs(
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
) -> AppPaths:
    """Platform default locations, ignoring explicit and ``AITOPSY_*`` overrides."""
    environ = os.environ if env is None else env
    family = platform_family(platform)
    user_home = _home(environ, home, family)

    if family == "windows":
        local = _from_env(environ, "LOCALAPPDATA") or user_home / "AppData" / "Local"
        roaming = _from_env(environ, "APPDATA") or user_home / "AppData" / "Roaming"
        return AppPaths(
            state_dir=local / APP_NAME / "state",
            config_file=roaming / APP_NAME / CONFIG_FILENAME,
            cache_dir=local / APP_NAME / "cache",
        )

    xdg_state = _from_env(environ, "XDG_STATE_HOME")
    xdg_config = _from_env(environ, "XDG_CONFIG_HOME")
    xdg_cache = _from_env(environ, "XDG_CACHE_HOME")

    if family == "macos":
        support = user_home / "Library" / "Application Support" / APP_NAME
        return AppPaths(
            state_dir=(xdg_state / APP_NAME) if xdg_state else support,
            config_file=(xdg_config / APP_NAME if xdg_config else support) / CONFIG_FILENAME,
            cache_dir=(xdg_cache or user_home / "Library" / "Caches") / APP_NAME,
        )

    return AppPaths(
        state_dir=(xdg_state or user_home / ".local" / "state") / APP_NAME,
        config_file=(xdg_config or user_home / ".config") / APP_NAME / CONFIG_FILENAME,
        cache_dir=(xdg_cache or user_home / ".cache") / APP_NAME,
    )


def resolve_paths(
    state_dir: str | os.PathLike[str] | None = None,
    config: str | os.PathLike[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: Path | None = None,
) -> AppPaths:
    """Resolve effective locations honoring flags, then ``AITOPSY_*`` env, then defaults."""
    environ = os.environ if env is None else env
    defaults = default_dirs(env=environ, platform=platform, home=home)

    resolved_state = (
        Path(state_dir).expanduser() if state_dir else _from_env(environ, ENV_STATE_DIR)
    ) or defaults.state_dir
    resolved_config = (
        Path(config).expanduser() if config else _from_env(environ, ENV_CONFIG)
    ) or defaults.config_file
    resolved_cache = _from_env(environ, ENV_CACHE_DIR)
    if resolved_cache is None:
        # An explicitly relocated state dir keeps its cache alongside it, so
        # An explicit state directory isolates storage. Source selection uses --root.
        explicit_state = bool(state_dir) or bool(environ.get(ENV_STATE_DIR, "").strip())
        resolved_cache = resolved_state / "cache" if explicit_state else defaults.cache_dir

    return AppPaths(state_dir=resolved_state, config_file=resolved_config, cache_dir=resolved_cache)


__all__ = [
    "APP_NAME",
    "BOARD_FILENAME",
    "CONFIG_FILENAME",
    "ENV_CACHE_DIR",
    "ENV_CONFIG",
    "ENV_STATE_DIR",
    "AppPaths",
    "default_dirs",
    "is_windows_drive_mount",
    "is_wsl",
    "platform_family",
    "resolve_paths",
    "wal_unsafe_reason",
    "workspace_path",
]
