"""User-local federation manifest (``federation.toml``) for ``aitopsy federate-specs``.

The manifest names *which* committed documents become canonical knowledge, where they
route (bucket / lane) and which curated aliases they may carry. It is user-local data
(it names private repos and paths) and is never part of the public source tree; see
``examples/federation.example.toml``.

.. code-block:: toml

    [federation]
    projects_root = "~/projects"
    registry = "~/projects/.registry/REGISTRY.md"   # status source for `discover`
    restricted_terms = []                            # additive to the built-in floor

    [[federation.sources]]
    repo = "my-site"                 # git checkout (under projects_root, or absolute)
    paths = ["README.md", "docs/*.md", "brand/tokens.css", "brand/logo.svg"]
    exclude = ["docs/drafts/**"]
    bucket = "publishing"
    aliases = ["my site brand kit"]  # curated; <= 8 per doc, <= 2 docs per alias

    [[federation.sources]]
    repo = "my-site"
    paths = ["docs/BRIEF.md", "AGENTS.md"]  # exact paths only (no * ? [ wildcards)
    allow_worktree = true            # read an uncommitted/untracked edit of these files

    [[federation.sources]]
    file = "~/projects/REGISTRY.md"  # an explicit, allow-listed working-tree file
    parser = "registry"
    bucket = "engineering"
    bucket_by_group = { "TOOLS" = "infosec" }

    [[federation.sources]]
    discover = ["*/docs/BRIEF.md"]   # globs under projects_root (committed files only)
    skip_registry_status = ["archived", "freezer", "decommissioned"]

Validation is strict (unknown keys, bad buckets/lanes/parsers fail with ``ConfigError``).
``allow_worktree = true`` is accepted only on ``repo`` / ``file`` sources whose paths are
exact (no ``*``, ``?`` or ``[`` wildcard, no absolute or ``..`` repo path): it lets the
named files be read from the working tree when they are untracked or differ from ``HEAD``.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.config import LANES
from aitopsy.errors import ConfigError

PARSERS = ("auto", "markdown", "text", "css_tokens", "svg", "registry")
MAX_ALIASES_PER_DOC = 8
MAX_DOCS_PER_ALIAS = 2
GLOB_CHARS = frozenset("*?[")
_SOURCE_KEYS = frozenset({
    "id", "repo", "paths", "file", "discover", "exclude", "bucket", "lane", "parser",
    "aliases", "metadata", "bucket_by_group", "bucket_by_card", "card_aliases",
    "skip_registry_status", "allow_worktree",
})
_ROOT_KEYS = frozenset({"projects_root", "registry", "restricted_terms", "sources"})


@dataclass(frozen=True, slots=True)
class SourceSpec:
    index: int
    id: str = ""
    repo: str | None = None
    paths: tuple[str, ...] = ()
    file: str | None = None
    discover: tuple[str, ...] = ()
    exclude: tuple[str, ...] = ()
    bucket: str = "engineering"
    lane: str | None = None
    parser: str = "auto"
    aliases: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)
    bucket_by_group: dict[str, str] = field(default_factory=dict)
    bucket_by_card: dict[str, str] = field(default_factory=dict)
    card_aliases: dict[str, tuple[str, ...]] = field(default_factory=dict)
    skip_registry_status: tuple[str, ...] = ("archived", "freezer", "decommissioned")
    allow_worktree: bool = False

    @property
    def label(self) -> str:
        return self.id or f"sources[{self.index}]"


@dataclass(frozen=True, slots=True)
class Manifest:
    path: Path
    projects_root: Path
    registry: Path | None = None
    restricted_terms: tuple[str, ...] = ()
    sources: tuple[SourceSpec, ...] = ()


def _expand(raw: str, base: Path | None = None) -> Path:
    path = Path(raw).expanduser()
    return path if path.is_absolute() or base is None else base / path


def _str_tuple(value: Any, what: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v.strip() for v in value):
        raise ConfigError(f"{what} must be a list of non-empty strings")
    return tuple(v.strip() for v in value)


def _str_map(value: Any, what: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict) or not all(
        isinstance(k, str) and isinstance(v, str) for k, v in value.items()
    ):
        raise ConfigError(f"{what} must be a table of strings")
    return {str(k): str(v) for k, v in value.items()}


def _worktree_flag(raw: dict[str, Any], label: str, paths: tuple[str, ...]) -> bool:
    """Validate ``allow_worktree``: exact, in-checkout paths of a repo/file source only."""
    flag = raw.get("allow_worktree", False)
    if not isinstance(flag, bool):
        raise ConfigError(f"[{label}].allow_worktree must be true or false")
    if not flag:
        return False
    if raw.get("discover"):
        raise ConfigError(f"[{label}] allow_worktree cannot be combined with discover globs")
    for path in (paths if raw.get("repo") else (str(raw.get("file") or ""),)):
        if any(ch in path for ch in GLOB_CHARS):
            raise ConfigError(f"[{label}] allow_worktree needs exact paths; {path!r} contains "
                              "a glob wildcard (* ? [)")
        pure = PurePosixPath(path)
        if raw.get("repo") and (pure.is_absolute() or ".." in pure.parts or not pure.parts):
            raise ConfigError(f"[{label}] allow_worktree paths must be relative and stay "
                              f"inside the checkout: {path!r}")
    return True


def _source(index: int, raw: Any, buckets: tuple[str, ...]) -> SourceSpec:
    label = f"federation.sources[{index}]"
    if not isinstance(raw, dict):
        raise ConfigError(f"[{label}] must be a table")
    unknown = sorted(set(raw) - _SOURCE_KEYS)
    if unknown:
        raise ConfigError(f"unknown key(s) in [{label}]: {', '.join(unknown)}")
    kinds = [k for k in ("repo", "file", "discover") if raw.get(k)]
    if len(kinds) != 1:
        raise ConfigError(f"[{label}] needs exactly one of repo / file / discover")
    if raw.get("repo") and not raw.get("paths"):
        raise ConfigError(f"[{label}] repo sources need paths = [...]")
    bucket = str(raw.get("bucket") or "engineering")
    for value, what in ((bucket, "bucket"),
                        *((b, "bucket_by_group") for b in _str_map(
                            raw.get("bucket_by_group"), label).values()),
                        *((b, "bucket_by_card") for b in _str_map(
                            raw.get("bucket_by_card"), label).values())):
        if buckets and value not in buckets:
            raise ConfigError(f"[{label}] {what} {value!r} is not a configured bucket",
                              details={"allowed": list(buckets)})
    lane = raw.get("lane")
    if lane is not None and lane not in LANES:
        raise ConfigError(f"[{label}].lane must be one of {', '.join(LANES)}")
    parser = str(raw.get("parser") or "auto")
    if parser not in PARSERS:
        raise ConfigError(f"[{label}].parser must be one of {', '.join(PARSERS)}")
    metadata = raw.get("metadata") or {}
    if not isinstance(metadata, dict):
        raise ConfigError(f"[{label}].metadata must be a table")
    cards = raw.get("card_aliases") or {}
    if not isinstance(cards, dict):
        raise ConfigError(f"[{label}].card_aliases must be a table of string lists")
    paths = _str_tuple(raw.get("paths"), f"{label}.paths")
    return SourceSpec(
        index=index, id=str(raw.get("id") or ""), repo=raw.get("repo") or None,
        paths=paths,
        file=raw.get("file") or None,
        discover=_str_tuple(raw.get("discover"), f"{label}.discover"),
        exclude=_str_tuple(raw.get("exclude"), f"{label}.exclude"),
        bucket=bucket, lane=lane, parser=parser,
        aliases=_str_tuple(raw.get("aliases"), f"{label}.aliases"),
        metadata=dict(metadata),
        bucket_by_group=_str_map(raw.get("bucket_by_group"), f"{label}.bucket_by_group"),
        bucket_by_card=_str_map(raw.get("bucket_by_card"), f"{label}.bucket_by_card"),
        card_aliases={str(k): _str_tuple(v, f"{label}.card_aliases.{k}")
                      for k, v in cards.items()},
        skip_registry_status=_str_tuple(
            raw.get("skip_registry_status", ["archived", "freezer", "decommissioned"]),
            f"{label}.skip_registry_status"),
        allow_worktree=_worktree_flag(raw, label, paths),
    )


def load_manifest(path: str | Path, *, buckets: tuple[str, ...] = ()) -> Manifest:
    """Parse and validate ``path`` (``buckets``: the config's allowed buckets)."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise ConfigError(f"federation manifest not found: {file}", details={"path": str(file)})
    try:
        data = tomllib.loads(file.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"invalid federation manifest {file}: {exc}") from exc
    root = data.get("federation")
    if not isinstance(root, dict) or set(data) - {"federation"}:
        raise ConfigError("the federation manifest needs exactly one [federation] table")
    unknown = sorted(set(root) - _ROOT_KEYS)
    if unknown:
        raise ConfigError(f"unknown key(s) in [federation]: {', '.join(unknown)}")
    projects = _expand(str(root.get("projects_root") or "~/projects"))
    registry = root.get("registry")
    sources = root.get("sources") or []
    if not isinstance(sources, list):
        raise ConfigError("[[federation.sources]] must be an array of tables")
    return Manifest(
        path=file, projects_root=projects,
        registry=_expand(str(registry), projects) if registry else None,
        restricted_terms=_str_tuple(root.get("restricted_terms"), "restricted_terms"),
        sources=tuple(_source(i, raw, tuple(buckets)) for i, raw in enumerate(sources)),
    )


__all__ = [
    "GLOB_CHARS",
    "MAX_ALIASES_PER_DOC",
    "MAX_DOCS_PER_ALIAS",
    "PARSERS",
    "Manifest",
    "SourceSpec",
    "load_manifest",
]
