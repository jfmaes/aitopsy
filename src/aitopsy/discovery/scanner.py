"""Read-only, bounded store discovery.

The scanner asks every adapter for candidate stores, drops excluded ("forgotten")
paths, de-duplicates by resolved path, and classifies each candidate by calling the
adapter's ``fingerprint()`` (its schema identification hook). It never opens a
store for writing and never follows directory symlinks while walking.

One filter per scan. :func:`scan` builds a single
:class:`~aitopsy.discovery.roots.PathFilter` from the roots, the configured exclusions
and the configured restricted terms (:func:`~aitopsy.discovery.roots.configured_filter`)
and binds it to every adapter before discovery, so ``probe``, ``plan-run`` and
incremental runs admit, sample and freeze the same paths. Built-in adapters (and
:class:`~aitopsy.sources._base.BaseAdapter` plugins) apply it before anything is read:
an excluded or restricted path is never listed below, sized, peeked, fingerprinted or
frozen. The kernel does not rely on a plugin for that: every reported candidate passes
the same filter before ``fingerprint()``, and stores the kernel snapshots itself get its
member filter (:meth:`ScanReport.member_filter`). Rebinding happens on every scan, so
no scan inherits another scan's configuration.

Bounds are explicit. Listings are sorted, irrelevant names are dropped *before* any
cap applies, and every inspection bound that stops before all possible sources were
seen is reported as a ``discovery_truncated`` issue with ``truncated: true``, which
``plan-run`` and incremental runs carry in their output: a partial inventory never
looks complete. Inspection results are shared by all built-ins within one scan
(:mod:`aitopsy.discovery.session`).
"""

from __future__ import annotations

import dataclasses
import inspect
import os
import sqlite3
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

from aitopsy.config import AitopsyConfig
from aitopsy.discovery.roots import PathFilter, configured_filter
from aitopsy.discovery.session import refuse, scan_session
from aitopsy.domain.source import DiscoveryRoots, SourceAdapter, StoreCandidate, StoreStatus
from aitopsy.errors import AccessError, AitopsyError, MissingDependencyError

DEFAULT_SKIP_DIRS = frozenset(
    {
        ".git",
        ".hg",
        ".svn",
        "node_modules",
        "__pycache__",
        ".venv",
        "venv",
        ".tox",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        "site-packages",
        "dist",
        "build",
        "target",
        ".cache",
        "AppData",
        "Library",
    }
)
TRUNCATED = "discovery_truncated"


def bounded_walk(
    root: str | os.PathLike[str],
    *,
    max_depth: int = 4,
    max_entries: int = 20_000,
    match: Callable[[Path], bool] | None = None,
    skip_dirs: frozenset[str] = DEFAULT_SKIP_DIRS,
    admit: Callable[[Path], bool] | None = None,
    on_truncated: Callable[[int], None] | None = None,
) -> Iterator[Path]:
    """Yield files under ``root`` (breadth-first, names sorted) within depth and entry budgets.

    Directory symlinks are never followed, unreadable directories are skipped, and
    the walk stops after ``max_entries`` directory entries have been examined. ``admit``
    prunes refused folders (nothing below them is listed) and skips refused files. When
    the entry budget runs out, ``on_truncated(max_entries)`` is called before the walk
    stops, so the caller can report the bound.
    """
    base = Path(root)
    if not base.is_dir() or (admit is not None and not admit(base)):
        return
    queue: deque[tuple[Path, int]] = deque([(base, 0)])
    seen = 0
    while queue:
        directory, depth = queue.popleft()
        try:
            with os.scandir(directory) as handle:
                entries = sorted(handle, key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            seen += 1
            if seen > max_entries:
                if on_truncated is not None:
                    on_truncated(max_entries)
                return
            try:
                if entry.is_dir(follow_symlinks=False):
                    if depth + 1 <= max_depth and entry.name not in skip_dirs and (
                        admit is None or admit(Path(entry.path))
                    ):
                        queue.append((Path(entry.path), depth + 1))
                elif entry.is_file(follow_symlinks=False):
                    path = Path(entry.path)
                    if (match is None or match(path)) and (admit is None or admit(path)):
                        yield path
            except OSError:
                continue


def sorted_files(
    root: str | os.PathLike[str],
    *,
    admit: Callable[[str], bool] | None = None,
    match: Callable[[str], bool] | None = None,
) -> Iterator[tuple[str, Path]]:
    """Regular files below ``root`` as ``(rel, path)`` in sorted path order.

    Depth-first with names sorted per folder: the order of ``sorted(root.rglob("*"))``,
    without materializing the tree. ``admit(rel)`` prunes refused folders (never listed)
    and skips refused files; ``match(rel)`` selects files. Symlinks are never followed and
    unreadable folders are skipped. Lazy, so a caller that stops early lists nothing more.
    """

    def listing(directory: str | os.PathLike[str]) -> Iterator[os.DirEntry[str]]:
        try:
            with os.scandir(directory) as handle:
                return iter(sorted(handle, key=lambda e: e.name))
        except OSError:
            return iter(())

    stack: list[tuple[Iterator[os.DirEntry[str]], str]] = [(listing(root), "")]
    while stack:
        entries, prefix = stack[-1]
        entry = next(entries, None)
        if entry is None:
            stack.pop()
            continue
        rel = prefix + entry.name
        try:
            if entry.is_symlink():
                continue
            is_dir = entry.is_dir(follow_symlinks=False)
            is_file = not is_dir and entry.is_file(follow_symlinks=False)
        except OSError:
            continue
        if admit is not None and not admit(rel):
            continue
        if is_dir:
            stack.append((listing(entry.path), rel + "/"))
        elif is_file and (match is None or match(rel)):
            yield rel, Path(entry.path)


def path_size(
    path: str | os.PathLike[str],
    *,
    max_files: int = 200_000,
    admit: Callable[[str], bool] | None = None,
) -> int:
    """Total byte size of a file, or of regular files below a directory (bounded).

    ``admit(rel)`` prunes refused folders and skips refused files, so the size (and an
    ``EMPTY`` status) reflects only what a snapshot of the store could hold.
    """
    target = Path(path)
    try:
        st = os.lstat(target)
        if not os.path.isdir(target):
            return st.st_size
    except OSError:
        return 0
    total = 0
    seen_dirs = 0
    stack: list[tuple[str, str]] = [(str(target), "")]
    while stack:
        dirpath, prefix = stack.pop()
        seen_dirs += 1
        if seen_dirs > max_files:
            break
        try:
            with os.scandir(dirpath) as it:
                for entry in it:
                    rel = prefix + entry.name
                    if admit is not None and not admit(rel):
                        continue
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append((entry.path, rel + "/"))
                        elif entry.is_file(follow_symlinks=False):
                            total += entry.stat(follow_symlinks=False).st_size
                    except OSError:
                        continue
        except OSError:
            continue
    return total


@dataclass(frozen=True, slots=True)
class ScanIssue:
    adapter_id: str
    path: str
    code: str
    message: str


@dataclass(frozen=True, slots=True)
class ScanReport:
    candidates: tuple[StoreCandidate, ...] = ()
    issues: tuple[ScanIssue, ...] = ()
    excluded: tuple[str, ...] = ()
    truncated: bool = False
    restricted: int = 0  # stores / drop-folder entries refused as restricted (never named)
    path_filter: PathFilter | None = field(default=None, compare=False, repr=False)

    def by_status(self, status: StoreStatus) -> tuple[StoreCandidate, ...]:
        return tuple(c for c in self.candidates if c.status is status)

    def member_filter(self, source_path: str | os.PathLike[str]
                      ) -> Callable[[str], bool] | None:
        """``rel -> bool`` of this scan's filter for a store the kernel snapshots itself
        (an adapter without its own ``take_snapshot``); ``None`` admits every member."""
        return None if self.path_filter is None else self.path_filter.member_admitter(
            source_path)

    def to_dict(self) -> dict[str, object]:
        return {
            "candidates": [
                {
                    "store_id": c.store_id,
                    "adapter_id": c.adapter_id,
                    "path": c.path,
                    "kind": c.kind,
                    "status": c.status.value,
                    "size_bytes": c.size_bytes,
                    "schema_version": c.match.schema_version if c.match else None,
                    "fingerprint": c.match.fingerprint if c.match else None,
                    "diagnostics": list(c.match.diagnostics) if c.match else [],
                }
                for c in self.candidates
            ],
            "issues": [dataclasses.asdict(i) for i in self.issues],
            "excluded": list(self.excluded),
            "restricted": self.restricted,
            "truncated": self.truncated,
        }


@dataclass(slots=True)
class _Acc:
    candidates: list[StoreCandidate] = field(default_factory=list)
    issues: list[ScanIssue] = field(default_factory=list)
    seen: set[tuple[str, str]] = field(default_factory=set)


def classify(adapter: SourceAdapter, candidate: StoreCandidate) -> StoreCandidate:
    """Fingerprint ``candidate`` and derive its final :class:`StoreStatus`."""
    if candidate.status is StoreStatus.EMPTY:
        return candidate
    try:
        match = adapter.fingerprint(candidate)
    except (PermissionError, AccessError):
        return dataclasses.replace(candidate, status=StoreStatus.LOCKED, match=None)
    except MissingDependencyError:
        return dataclasses.replace(candidate, status=StoreStatus.DETECTED_UNSUPPORTED)
    if candidate.status is StoreStatus.LOCKED:
        return dataclasses.replace(candidate, match=match)
    status = StoreStatus.READY if match.supported else StoreStatus.DETECTED_UNSUPPORTED
    return dataclasses.replace(candidate, status=status, match=match)


def _looks_like_sqlite(path: str) -> bool:
    try:
        with open(path, "rb") as handle:
            return handle.read(16) == b"SQLite format 3\x00"
    except OSError:
        return False


def _kernel_candidate(adapter_id: str, candidate: StoreCandidate) -> StoreCandidate | None:
    """Kernel-bound identity: an adapter only reports stores under its own id.

    First-party adapters mint their own store ids; entry-point plugins get the
    kernel-derived ``store_id`` so a plugin can never impersonate another store.
    """
    if candidate.adapter_id != adapter_id:
        return None
    from aitopsy.sources.registry import plugin_origin  # local: avoid import cycle

    if plugin_origin(adapter_id) is None:
        return candidate
    from aitopsy.sources._util import store_id_for

    return dataclasses.replace(candidate, store_id=store_id_for(adapter_id, candidate.path))


def _takes_path_filter(bind: Callable[..., object]) -> bool:
    try:
        params = inspect.signature(bind).parameters
    except (TypeError, ValueError):
        return False
    return "path_filter" in params or any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()
    )


def _bind(adapter: SourceAdapter, roots: DiscoveryRoots, allowed: PathFilter) -> None:
    """Bind this scan's filter onto ``adapter`` (replacing any earlier scan's binding).

    Built-ins and :class:`~aitopsy.sources._base.BaseAdapter` plugins take it
    explicitly (``bind_roots(roots, path_filter=...)``), so their ``discover()`` keeps it.
    A third-party ``bind_roots(roots)`` keeps its old contract; the kernel then sets the
    filter through ``set_path_filter`` when the adapter offers it, and filters every
    candidate the adapter reports either way.
    """
    bind = getattr(adapter, "bind_roots", None)
    if not callable(bind):
        return
    if _takes_path_filter(bind):
        bind(roots, path_filter=allowed)
        return
    bind(roots)
    setter = getattr(adapter, "set_path_filter", None)
    if callable(setter):
        setter(allowed)


def _discover_one(adapter: SourceAdapter, roots: DiscoveryRoots, allowed: PathFilter,
                  acc: _Acc, limit: int) -> bool:
    adapter_id = adapter.descriptor.adapter_id
    try:
        _bind(adapter, roots, allowed)
    except (AitopsyError, OSError, TypeError, ValueError) as exc:
        acc.issues.append(ScanIssue(
            adapter_id, "", "bind_failed",
            f"{type(exc).__name__}: the scan's exclusion filter could not be bound, so the "
            "adapter was skipped rather than risk reading an excluded path"))
        return False
    try:
        found: Iterable[StoreCandidate] = adapter.discover(roots)
        for reported in found:
            if len(acc.candidates) >= limit:
                return True
            candidate = _kernel_candidate(adapter_id, reported)
            if candidate is None:
                acc.issues.append(ScanIssue(adapter_id, "", "adapter_id_mismatch",
                                            "candidate reported under a foreign adapter id"))
                continue
            if not allowed.allows(candidate.path):
                refuse(candidate.path, allowed.refusal(candidate.path) == "restricted")
                continue
            key = (adapter_id, os.path.normcase(os.path.realpath(candidate.path)))
            if key in acc.seen:
                continue
            acc.seen.add(key)
            try:
                acc.candidates.append(classify(adapter, candidate))
            except AitopsyError as exc:
                acc.issues.append(ScanIssue(adapter_id, candidate.path, exc.code, exc.message))
            except (OSError, ValueError, sqlite3.Error) as exc:
                status = (
                    StoreStatus.LOCKED
                    if candidate.kind == "sqlite" and _looks_like_sqlite(candidate.path)
                    else StoreStatus.DETECTED_UNSUPPORTED
                )
                acc.issues.append(
                    ScanIssue(adapter_id, candidate.path, "fingerprint_failed", str(exc))
                )
                acc.candidates.append(dataclasses.replace(candidate, status=status))
    except AitopsyError as exc:
        acc.issues.append(ScanIssue(adapter_id, "", exc.code, exc.message))
    except OSError as exc:
        acc.issues.append(ScanIssue(adapter_id, "", "discover_failed", str(exc)))
    return False


def scan(
    roots: DiscoveryRoots,
    adapters: Iterable[SourceAdapter] | None = None,
    *,
    max_candidates: int = 5_000,
    config: AitopsyConfig | None = None,
    path_filter: PathFilter | None = None,
) -> ScanReport:
    """Discover and classify stores for ``adapters``.

    Default adapters: built-ins plus only the ``[sources.max_trust]`` plugins of
    ``config`` (or of the active allow-list when no config is given). ``config`` also
    supplies the restricted terms of the scan's filter (see the module docstring); pass
    it from every caller. A failing adapter is reported as a :class:`ScanIssue` and never
    aborts the scan.
    """
    if adapters is None:
        if config is not None:
            from aitopsy.sources.plugin_policy import configured_adapters  # local: cycle

            adapters = configured_adapters(config).values()
        else:
            from aitopsy.sources.registry import discover_all  # local: avoid import cycle

            adapters = discover_all().values()
    # ``path_filter`` replaces the configured filter for a caller that classifies what it
    # reads itself (``aitopsy transcripts --isolated hidden``); every other caller omits it.
    allowed = path_filter if path_filter is not None else configured_filter(roots, config)
    acc = _Acc()
    truncated = False
    with scan_session() as session:
        for adapter in adapters:
            session.adapter_id = adapter.descriptor.adapter_id
            if _discover_one(adapter, roots, allowed, acc, max_candidates):
                truncated = True
                acc.issues.append(ScanIssue(
                    session.adapter_id, "", TRUNCATED,
                    f"discovery stopped at {max_candidates} candidate stores, so this and "
                    "later adapters were not fully scanned; narrow --root / "
                    "[sources].roots or add [sources].exclude patterns"))
                break
    bounds = [ScanIssue(n.adapter_id, n.path, TRUNCATED, n.message) for n in session.notes]
    ordered = sorted(acc.candidates, key=lambda c: (c.adapter_id, c.path))
    return ScanReport(
        candidates=tuple(ordered),
        issues=(*acc.issues, *bounds),
        excluded=tuple(session.refused),
        truncated=truncated or bool(bounds),
        restricted=len(session.restricted),
        path_filter=allowed,
    )


__all__ = [
    "DEFAULT_SKIP_DIRS",
    "TRUNCATED",
    "ScanIssue",
    "ScanReport",
    "bounded_walk",
    "classify",
    "path_size",
    "scan",
    "sorted_files",
]
