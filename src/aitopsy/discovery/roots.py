"""Multi-OS discovery root matrix (Linux, macOS, Windows, and WSL2 cross-mounts).

Nothing here touches source stores: it only resolves *where* to look. Every input
(environment, platform, home, ``/proc/version`` banner, WSL mount base) is
injectable so resolution is testable without the real user profile. No user name
is ever hardcoded; the Windows profile seen from WSL is derived from the
environment (``AITOPSY_WINDOWS_HOME``, ``USERPROFILE``) or by matching the Linux
login name against ``/mnt/<drive>/Users/*``.

:class:`PathFilter` also enforces the non-overridable restricted-workspace gate
(:mod:`aitopsy.policy.restricted`) *before any file is read*: a store member whose path
below its discovery root carries a restricted token (``~/.claude/projects/<encoded
cwd>/...`` session dirs, worktrees, exported workspace folders) is excluded exactly like a
user exclusion. Segments of the root itself (the profile home) are never tokenized.
:func:`configured_filter` adds the configured ``[privacy].restricted_terms`` to the
built-in floor; every scan (``probe``, ``plan-run``, incremental runs) uses it.

Two levels apply. A *store* (a root-matrix path, or one top-level entry of an export
drop folder) must pass :meth:`PathFilter.allows`: exclusions, the restricted gate and an
include allow-list. A *member* below an admitted store only passes
:meth:`PathFilter.excludes` (includes already selected the store). Paths are the
boundary: members inside an archive (ZIP/TAR) or rows inside a database (SQLite,
protobuf) have no filesystem path and are not path-filtered; exclude the archive or
database file itself. Their workspace is only known after decoding, so the restricted
gate reaches them at triage (``T0e``) before any unit is mapped.
"""

from __future__ import annotations

import fnmatch
import os
import re
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.config import SourcesConfig
from aitopsy.domain.source import DiscoveryRoots
from aitopsy.paths import is_wsl
from aitopsy.policy.restricted import (
    RestrictedMatcher,
    default_matcher,
    matcher_for,
    path_segments,
)

PLATFORM_KEYS: tuple[str, ...] = ("linux", "darwin", "win32", "wsl")
ENV_WINDOWS_HOME = "AITOPSY_WINDOWS_HOME"
# Distinct path segments whose restricted verdict one filter remembers (then it forgets).
SEGMENT_CACHE_SIZE = 65_536

_SKIP_PROFILES = frozenset({"public", "default", "default user", "all users", "defaultapppool"})
_WIN_DRIVE_PATH = re.compile(r"^(?P<drive>[A-Za-z]):[\\/](?P<rest>.*)$")

_XDG = ".config"
_MAC = "Library/Application Support"
_WIN = "AppData/Roaming"
_WIN_LOCAL = "AppData/Local"


def _per_os(*rel: str) -> dict[str, tuple[str, ...]]:
    return {"linux": rel, "darwin": rel, "win32": rel}


def _app(*suffixes: str) -> dict[str, tuple[str, ...]]:
    return {
        "linux": tuple(f"{_XDG}/{s}" for s in suffixes),
        "darwin": tuple(f"{_MAC}/{s}" for s in suffixes),
        "win32": tuple(f"{_WIN}/{s}" for s in suffixes),
    }


def _vscode_family(*products: str) -> dict[str, tuple[str, ...]]:
    rels = [f"{p}/User/workspaceStorage" for p in products]
    rels += [f"{p}/User/globalStorage/emptyWindowChatSessions" for p in products]
    return _app(*rels)


# adapter_id -> os key -> home-relative globs (POSIX separators, expanded per root).
ROOT_MATRIX: dict[str, dict[str, tuple[str, ...]]] = {
    "claude_code": _per_os(".claude/projects", ".claude/history.jsonl"),
    "codex": _per_os(
        ".codex/sessions",
        ".codex/archived_sessions",
        ".codex/history.jsonl",
        ".codex/state*.sqlite",
        ".codex/thread_history_*.sqlite",
    ),
    "t3_code": _per_os(
        ".t3/userdata/statev2.sqlite", ".t3/userdata/state.sqlite", ".t3/state.sqlite"
    ),
    "opencode": {
        "linux": (".local/share/opencode/storage", ".local/share/opencode/opencode.db"),
        "darwin": (
            ".local/share/opencode/storage",
            ".local/share/opencode/opencode.db",
            f"{_MAC}/opencode/storage",
        ),
        "win32": (
            ".local/share/opencode/storage",
            ".local/share/opencode/opencode.db",
            f"{_WIN_LOCAL}/opencode/storage",
        ),
    },
    "cursor": _app(
        "Cursor/User/globalStorage/state.vscdb",
        "Cursor/User/globalStorage/conversation-search.db",
        "Cursor/User/workspaceStorage/*/state.vscdb",
    ),
    "antigravity": _per_os(
        ".gemini/antigravity/brain",
        ".gemini/antigravity/conversations",
        ".gemini/antigravity/conversations/*.db",
        ".t3/userdata/providers/antigravity/*/brain",
        ".t3/userdata/providers/antigravity/*/conversations",
        ".t3/userdata/providers/antigravity/*/conversations/*.db",
        ".t3/userdata/providers/antigravity/*/*/brain",
        ".t3/userdata/providers/antigravity/*/*/conversations",
        ".t3/userdata/providers/antigravity/*/*/conversations/*.db",
        ".t3/userdata/providers/antigravity/*/*/.gemini/*/brain",
        ".t3/userdata/providers/antigravity/*/*/.gemini/*/conversations",
        ".t3/userdata/providers/antigravity/*/*/.gemini/*/conversations/*.db",
    ),
    "vscode_chat": _vscode_family("Code", "Code - Insiders", "VSCodium"),
    "gemini_cli": _per_os(".gemini/tmp", ".gemini/history"),
    "aider": _per_os(".aider.chat.history.md", ".aider.input.history"),
    "grok_build": _per_os(".grok/sessions"),
    "claude_desktop": _app("Claude/local-agent-mode-sessions"),
}

# Directories (relative to each home) where official web-export archives land.
EXPORT_DROP_DIRS: tuple[str, ...] = ("Downloads", "Desktop")


def detect_platform_key(
    *,
    platform: str | None = None,
    env: Mapping[str, str] | None = None,
    proc_version: str | None = None,
) -> str:
    """Return one of :data:`PLATFORM_KEYS` for the running (or injected) host."""
    plat = platform if platform is not None else sys.platform
    if plat.startswith("win") or plat == "cygwin":
        return "win32"
    if plat == "darwin":
        return "darwin"
    if plat.startswith("linux") and is_wsl(env, proc_version):
        return "wsl"
    return "linux"


def _home_for(env: Mapping[str, str], platform_key: str, home: str | os.PathLike[str] | None):
    if home is not None:
        return Path(home)
    key = "USERPROFILE" if platform_key == "win32" else "HOME"
    value = env.get(key)
    return Path(value) if value else Path.home()


def windows_path_to_wsl(value: str, mnt_base: str = "/mnt") -> str | None:
    """Translate ``C:\\Users\\name`` into ``/mnt/c/Users/name`` (``None`` if not a drive path)."""
    match = _WIN_DRIVE_PATH.match(value.strip())
    if match is None:
        return None
    rest = match["rest"].replace("\\", "/").strip("/")
    base = PurePosixPath(mnt_base) / match["drive"].lower()
    return str(base / rest) if rest else str(base)


def _profile_dirs(mnt_base: Path) -> Iterator[Path]:
    try:
        drives = sorted(p for p in mnt_base.iterdir() if len(p.name) == 1 and p.name.isalpha())
    except OSError:
        return
    for drive in drives:
        users = drive / "Users"
        try:
            entries = sorted(users.iterdir())
        except OSError:
            continue
        for entry in entries:
            if entry.name.lower() in _SKIP_PROFILES or entry.name.startswith("."):
                continue
            try:
                if entry.is_dir() and not entry.is_symlink():
                    yield entry
            except OSError:
                continue


def discover_windows_home(
    env: Mapping[str, str] | None = None,
    *,
    mnt_base: str | os.PathLike[str] = "/mnt",
) -> str | None:
    """Locate the Windows profile from inside WSL without hardcoding any user name.

    Precedence: ``AITOPSY_WINDOWS_HOME`` -> ``USERPROFILE`` (translated) -> the
    ``/mnt/<drive>/Users/<name>`` directory whose name matches ``USER``/``LOGNAME``
    (case-insensitive) -> the only real profile when exactly one exists.
    """
    environ = os.environ if env is None else env
    explicit = environ.get(ENV_WINDOWS_HOME, "").strip()
    if explicit:
        return windows_path_to_wsl(explicit, str(mnt_base)) or explicit
    profile = environ.get("USERPROFILE", "").strip()
    if profile:
        translated = windows_path_to_wsl(profile, str(mnt_base))
        if translated and Path(translated).is_dir():
            return str(Path(translated))
    candidates = list(_profile_dirs(Path(mnt_base)))
    logins = {environ.get(k, "").strip().lower() for k in ("USER", "LOGNAME")} - {""}
    for candidate in candidates:
        if candidate.name.lower() in logins:
            return str(candidate)
    return str(candidates[0]) if len(candidates) == 1 else None


@dataclass(frozen=True, slots=True)
class PathFilter:
    """Include/exclude filter over absolute paths (globs or plain path prefixes).

    Excludes always win ("forgotten sources"). An empty include list admits all.
    Patterns may use ``~`` and are compared with POSIX separators, case-sensitively
    except on Windows-style drive paths. Restricted workspaces (tokens of the path below
    the longest matching ``anchors`` root) are always excluded.

    A filter remembers the restricted verdict of each distinct path segment (bounded by
    :data:`SEGMENT_CACHE_SIZE`), so checking every member of a large store tokenizes each
    folder name once, not once per file below it.
    """

    include: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    restricted: RestrictedMatcher | None = field(default_factory=default_matcher)
    anchors: tuple[str, ...] = ()
    _anchor_keys: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)
    _segments: dict[str, bool] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        keys = dict.fromkeys(self._norm(a) for a in self.anchors if a)
        object.__setattr__(self, "_anchor_keys", tuple(sorted(keys, key=len, reverse=True)))

    def restricted_path(self, path: str | os.PathLike[str]) -> bool:
        """True when ``path`` (below its discovery root) names a restricted workspace."""
        if self.restricted is None:
            return False
        target = self._norm(os.fspath(path))
        tail = target
        for anchor in self._anchor_keys:
            if target == anchor:
                return False
            if target.startswith(anchor.rstrip("/") + "/"):
                tail = target[len(anchor.rstrip("/")) + 1 :]
                break
        cache = self._segments
        for segment in path_segments(tail):
            hit = cache.get(segment)
            if hit is None:
                if len(cache) >= SEGMENT_CACHE_SIZE:
                    cache.clear()
                hit = cache[segment] = self.restricted.segment_hit(segment)
            if hit:
                return True
        return False

    @staticmethod
    def _norm(value: str) -> str:
        text = os.path.expanduser(value).replace("\\", "/")
        if _WIN_DRIVE_PATH.match(text):
            text = text.lower()
        return text.rstrip("/") or "/"

    @classmethod
    def _matches(cls, path: str, pattern: str) -> bool:
        target, pat = cls._norm(path), cls._norm(pattern)
        if any(ch in pat for ch in "*?["):
            return fnmatch.fnmatchcase(target, pat) or fnmatch.fnmatchcase(target, pat + "/*")
        return target == pat or target.startswith(pat + "/")

    def excludes(self, path: str | os.PathLike[str]) -> bool:
        """True when an exclude pattern (or the restricted gate) covers ``path``."""
        text = os.fspath(path)
        return any(self._matches(text, pat) for pat in self.exclude) or self.restricted_path(text)

    def allows(self, path: str | os.PathLike[str]) -> bool:
        text = os.fspath(path)
        if self.excludes(text):
            return False
        return not self.include or any(self._matches(text, pat) for pat in self.include)

    def refusal(self, path: str | os.PathLike[str]) -> str | None:
        """Why a store path is refused: ``restricted``, ``excluded``, ``not_included``.

        ``None`` when :meth:`allows` admits it. A restricted path is reported as such even
        when an exclusion also covers it, so callers can avoid echoing its name.
        """
        text = os.fspath(path)
        if self.restricted_path(text):
            return "restricted"
        if any(self._matches(text, pat) for pat in self.exclude):
            return "excluded"
        if self.include and not any(self._matches(text, pat) for pat in self.include):
            return "not_included"
        return None

    def member_admitter(self, source_path: str | os.PathLike[str]
                        ) -> Callable[[str], bool] | None:
        """``rel -> bool`` for members below the store ``source_path`` (``None``: admit all).

        Only exclusions and the restricted gate apply below a store; its includes already
        selected the store itself.
        """
        if not self.exclude and self.restricted is None:
            return None
        base = Path(source_path)
        return lambda rel: not self.excludes(str(base / rel))


def resolve_roots(
    sources: SourcesConfig | None = None,
    *,
    extra_roots: Iterable[str] = (),
    include: Iterable[str] = (),
    env: Mapping[str, str] | None = None,
    platform: str | None = None,
    home: str | os.PathLike[str] | None = None,
    proc_version: str | None = None,
    mnt_base: str | os.PathLike[str] = "/mnt",
) -> DiscoveryRoots:
    """Build :class:`DiscoveryRoots` from config plus OS defaults.

    ``config.sources.roots`` become ``roots``; CLI-supplied paths and the export
    ``inbox_dir`` become ``extra_roots``; ``config.sources.exclude`` (plus any
    ``include`` allow-list, encoded as ``+pattern``) are carried in ``exclude``.
    """
    environ = os.environ if env is None else env
    cfg = sources or SourcesConfig()
    key = detect_platform_key(platform=platform, env=environ, proc_version=proc_version)
    user_home = _home_for(environ, key, home)
    windows_home = discover_windows_home(environ, mnt_base=mnt_base) if key == "wsl" else None
    extras = [os.path.expanduser(p) for p in extra_roots]
    if cfg.inbox_dir:
        extras.append(os.path.expanduser(cfg.inbox_dir))
    excludes = [*cfg.exclude, *(f"+{pat}" for pat in include)]
    return DiscoveryRoots(
        home=str(user_home),
        roots=tuple(os.path.expanduser(r) for r in cfg.roots),
        extra_roots=tuple(dict.fromkeys(extras)),
        exclude=tuple(excludes),
        windows_home=windows_home,
    )


def path_filter(roots: DiscoveryRoots, restricted: RestrictedMatcher | None = None
                ) -> PathFilter:
    """Decode :attr:`DiscoveryRoots.exclude` (``+pattern`` entries are includes).

    The restricted gate is anchored at every discovery root, so only path segments
    *below* a root are tokenized.
    """
    includes = tuple(p[1:] for p in roots.exclude if p.startswith("+"))
    excludes = tuple(p for p in roots.exclude if not p.startswith("+"))
    anchors = tuple(r for r in roots.all_roots() if r)
    return PathFilter(include=includes, exclude=excludes,
                      restricted=restricted or default_matcher(), anchors=anchors)


def configured_filter(roots: DiscoveryRoots, config: Any = None) -> PathFilter:
    """The one filter a scan applies: ``roots``' exclusions and includes plus the
    configured ``[privacy].restricted_terms`` on top of the built-in restricted floor.

    ``probe``, ``plan-run`` and incremental discovery all build it this way, so they
    admit, sample and freeze exactly the same paths.
    """
    return path_filter(roots, matcher_for(config))


def home_roots(roots: DiscoveryRoots) -> tuple[str, ...]:
    """Profile-like roots expanded through :data:`ROOT_MATRIX`.

    Every supplied root participates, in :meth:`DiscoveryRoots.all_roots` order (home,
    configured ``roots``, CLI/inbox ``extra_roots``, the WSL Windows profile), so an
    ``ingest --root a --root b`` and a ``probe --root a --root b`` expand the same
    matrix no matter which field the caller put the additional roots in.
    """
    return tuple(r for r in roots.all_roots() if r)


def override_roots(
    sources: SourcesConfig | None,
    roots: Iterable[str | os.PathLike[str]],
    *,
    exclusions: Iterable[str] = (),
    include: Iterable[str] = (),
) -> DiscoveryRoots:
    """Hermetic roots for an explicit ``--root`` override (probe and ingest alike).

    The first root acts as the profile home; every additional root is both a profile
    root (matrix expansion) and an extra root (export inbox / generic transcripts).
    No OS home, WSL cross-mount, or configured root is consulted. Config excludes and
    the caller's ``exclusions`` are always carried (excludes win over includes).
    """
    resolved = [os.path.expanduser(os.fspath(r)) for r in roots]
    resolved = list(dict.fromkeys(r for r in resolved if r))
    if not resolved:
        raise ValueError("a roots override must name at least one directory")
    cfg = sources or SourcesConfig()
    rest = tuple(resolved[1:])
    excludes = [*cfg.exclude, *exclusions, *(f"+{pat}" for pat in include)]
    return DiscoveryRoots(
        home=resolved[0],
        roots=rest,
        extra_roots=rest,
        exclude=tuple(dict.fromkeys(excludes)),
        windows_home=None,
    )


def _static_prefix(base: Path, rel: str) -> Path:
    """The part of ``base / rel`` before its first wildcard segment."""
    fixed: list[str] = []
    for part in rel.split("/"):
        if any(c in part for c in "*?["):
            break
        fixed.append(part)
    return base.joinpath(*fixed)


def expand_matrix(adapter_id: str, roots: DiscoveryRoots,
                  path_filter: PathFilter | None = None) -> list[Path]:
    """Expand :data:`ROOT_MATRIX` globs for ``adapter_id`` under every profile root.

    All OS variants are tried for every root (a WSL home can hold a Windows-style
    profile and vice versa); only paths that exist are returned, de-duplicated. A glob
    whose fixed prefix ``path_filter`` excludes is never expanded (nothing below an
    excluded folder is listed); exact paths are returned for the caller to refuse.
    """
    rels: list[str] = []
    for os_rels in ROOT_MATRIX.get(adapter_id, {}).values():
        rels.extend(r for r in os_rels if r not in rels)
    found: dict[str, Path] = {}
    for root in home_roots(roots):
        base = Path(root)
        for rel in rels:
            wild = any(c in rel for c in "*?[")
            if wild and path_filter is not None and path_filter.excludes(
                    _static_prefix(base, rel)):
                continue
            try:
                matches = sorted(base.glob(rel)) if wild else [base / rel]
            except (OSError, ValueError):
                continue
            for match in matches:
                try:
                    if match.exists():
                        found.setdefault(os.path.normcase(str(match.absolute())), match)
                except OSError:
                    continue
    return list(found.values())


__all__ = [
    "ENV_WINDOWS_HOME",
    "EXPORT_DROP_DIRS",
    "PLATFORM_KEYS",
    "ROOT_MATRIX",
    "SEGMENT_CACHE_SIZE",
    "PathFilter",
    "configured_filter",
    "detect_platform_key",
    "discover_windows_home",
    "expand_matrix",
    "home_roots",
    "override_roots",
    "path_filter",
    "resolve_roots",
    "windows_path_to_wsl",
]
