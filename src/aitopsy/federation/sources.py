"""Gated, read-only collection of committed canonical documents.

The restricted-workspace gate (:mod:`aitopsy.policy.restricted`: path tokens below the
projects root, linked-worktree main checkout, ``.git`` remotes) runs *before any file
is opened*. Files inside a git checkout are read as their committed ``HEAD`` blobs via
``git cat-file`` -- never from the working tree -- so a half-edited draft can never be
federated, and an untracked or uncommitted file is skipped. Explicitly allow-listed
files outside any checkout (``file = ...``) are read from disk.

The one opt-in exception is ``allow_worktree = true`` on a source with exact paths: when
such a file is untracked or differs from its ``HEAD`` blob, the working-tree copy is read
instead (``origin = "file"``, no commit) -- still only after the gate, only as a regular
file inside the checkout (a symlink is refused, also at ``open`` time via ``O_NOFOLLOW``)
and only up to ``MAX_DOC_BYTES``.

Every document read from a checkout carries the exact project compartment of that
checkout (``project_key_for_path`` of its Git top level, the same key the MCP server
derives from ``--workspace``) and the top level itself. Two checkouts with the same
directory name share a ``doc_key``; the later one is skipped as ``doc_key_conflict``
(never silently merged), which also holds any ``--purge-missing``.
"""

from __future__ import annotations

import fnmatch
import hashlib
import os
import re
import stat
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.federation.manifest import Manifest, SourceSpec
from aitopsy.policy.restricted import RestrictedMatcher, git_identity

MAX_DOC_BYTES = 1_048_576
_GIT_TIMEOUT_S = 30.0
_SLUG_RE = re.compile(r"[^a-z0-9._-]+")


@dataclass(frozen=True, slots=True)
class SourceDoc:
    doc_key: str
    repo_slug: str
    rel_path: str
    content: bytes
    spec: SourceSpec
    git_commit: str | None = None
    date: str | None = None
    origin: str = "git"
    project_key: str | None = None
    workspace: str | None = None

    @property
    def blob_hash(self) -> str:
        return hashlib.sha256(self.content).hexdigest()


@dataclass(slots=True)
class Collected:
    docs: list[SourceDoc] = field(default_factory=list)
    skipped: list[dict[str, str]] = field(default_factory=list)

    def skip(self, spec: SourceSpec, subject: str, reason: str) -> None:
        if reason.startswith("restricted"):  # never echo a restricted workspace's name
            subject = "<restricted:" + hashlib.sha256(subject.encode()).hexdigest()[:10] + ">"
        self.skipped.append({"source": spec.label, "subject": subject, "reason": reason})


def slug(text: str) -> str:
    return _SLUG_RE.sub("-", str(text).strip().lower()).strip("-.") or "root"


def _git(top: Path, *args: str, binary: bool = False) -> bytes | str | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1")
    try:
        proc = subprocess.run(
            ["git", "-C", str(top), *args], capture_output=True, timeout=_GIT_TIMEOUT_S,
            env=env, check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout if binary else proc.stdout.decode("utf-8", errors="replace").strip()


def git_toplevel(path: Path) -> Path | None:
    base = path if path.is_dir() else path.parent
    out = _git(base, "rev-parse", "--show-toplevel")
    return Path(str(out)) if out else None


def checkout_scope(top: Path) -> tuple[str | None, str]:
    """``(project_key, workspace)`` of a checkout top level (as Git reports it)."""
    return project_key_for_path(str(top)), str(top)


def read_committed(workspace: str, commit: str, rel: str) -> bytes | None:
    """The committed blob ``commit:rel`` of ``workspace`` (size-capped), else ``None``."""
    top = Path(workspace)
    size = _git(top, "cat-file", "-s", f"{commit}:{rel}")
    if size is None or not str(size).isdigit() or int(str(size)) > MAX_DOC_BYTES:
        return None
    blob = _git(top, "cat-file", "blob", f"{commit}:{rel}", binary=True)
    return blob if isinstance(blob, bytes) else None


def read_worktree_file(workspace: str, rel: str) -> bytes | None:
    """A regular, non-symlinked file inside ``workspace`` (size-capped), else ``None``."""
    top = Path(workspace)
    path = top / rel
    try:
        if path.is_symlink() or not path.is_file():
            return None
        path.resolve().relative_to(top.resolve())
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except (OSError, ValueError):
        return None
    with os.fdopen(fd, "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            return None
        data = handle.read(MAX_DOC_BYTES + 1)
    return data if len(data) <= MAX_DOC_BYTES else None


def _rel_to(path: Path, root: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


class Gate:
    """The restricted gate, anchored at the manifest's projects root."""

    def __init__(self, manifest: Manifest, matcher: RestrictedMatcher) -> None:
        self.root = manifest.projects_root
        self.matcher = matcher

    def path_reason(self, path: Path) -> str | None:
        if self.matcher.match_path(_rel_to(path, self.root)):
            return "restricted_path"
        return None

    def checkout_reason(self, top: Path) -> str | None:
        """Checkout path tokens, its linked worktree's main checkout, and its remotes."""
        if self.path_reason(top):
            return "restricted_path"
        main, remotes = git_identity(str(top))
        if main is not None and self.path_reason(Path(main)):
            return "restricted_worktree"
        if any(self.matcher.match_remote(url) for url in remotes):
            return "restricted_remote"
        return None


def _excluded(rel: str, patterns: tuple[str, ...]) -> bool:
    return any(fnmatch.fnmatchcase(rel, pat) or fnmatch.fnmatchcase(rel, pat.rstrip("/") + "/*")
               for pat in patterns)


def _read_worktree(top: Path, rel: str, gate: Gate) -> tuple[bytes | None, str]:
    """Bytes of the working-tree file ``top/rel`` (call only after the gate passed).

    Returns ``(None, reason)`` when the file must not be read: missing, a symlink (or a
    path escaping the checkout through a symlinked directory), not a regular file,
    restricted once resolved, or larger than ``MAX_DOC_BYTES``.
    """
    path = top / rel
    if path.is_symlink():
        return None, "symlink"
    if not path.exists():
        return None, "missing"
    if not path.is_file():
        return None, "not_a_regular_file"
    resolved = path.resolve()
    try:
        resolved.relative_to(top.resolve())
    except ValueError:
        return None, "outside_checkout"
    if gate.path_reason(resolved):
        return None, "restricted_path"
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except OSError:
        return None, "unreadable"
    with os.fdopen(fd, "rb") as handle:
        info = os.fstat(handle.fileno())
        if not stat.S_ISREG(info.st_mode):
            return None, "not_a_regular_file"
        if info.st_size > MAX_DOC_BYTES:
            return None, "too_large"
        data = handle.read(MAX_DOC_BYTES + 1)
    if len(data) > MAX_DOC_BYTES:
        return None, "too_large"
    return data, ""


def _worktree_doc(top: Path, rel: str, spec: SourceSpec, gate: Gate, out: Collected,
                  repo_slug: str, head_blob: bytes | None) -> SourceDoc | bool | None:
    """``allow_worktree``: the on-disk copy when it is untracked or differs from ``HEAD``.

    Returns a ``SourceDoc`` (read from disk), ``None`` (skipped, reason recorded) or
    ``False`` (the working tree matches ``HEAD``, or is gone while ``HEAD`` still has the
    file: the caller keeps the committed blob).
    """
    data, reason = _read_worktree(top, rel, gate)
    if data is None:
        if reason == "missing" and head_blob is not None:
            return False
        out.skip(spec, f"{repo_slug}/{rel}", reason)
        return None
    if head_blob is not None and data == head_blob:
        return False
    mtime = (top / rel).lstat().st_mtime
    stamp = datetime.fromtimestamp(mtime, UTC).strftime("%Y-%m-%d")
    return SourceDoc(f"{repo_slug}/{rel}", repo_slug, rel, data, spec, None, stamp, "file",
                     *checkout_scope(top))


def _committed(top: Path, rel: str, spec: SourceSpec, gate: Gate, out: Collected,
               repo_slug: str, commit: str) -> SourceDoc | None:
    if gate.path_reason(top / rel):
        out.skip(spec, f"{repo_slug}/{rel}", "restricted_path")
        return None
    if _excluded(rel, spec.exclude):
        out.skip(spec, f"{repo_slug}/{rel}", "excluded")
        return None
    size = _git(top, "cat-file", "-s", f"{commit}:{rel}") if commit else None
    if size is None:
        if spec.allow_worktree:
            found = _worktree_doc(top, rel, spec, gate, out, repo_slug, None)
            return found if isinstance(found, SourceDoc) else None
        out.skip(spec, f"{repo_slug}/{rel}", "not_committed")
        return None
    if int(str(size) or 0) > MAX_DOC_BYTES:
        out.skip(spec, f"{repo_slug}/{rel}", "too_large")
        return None
    blob = _git(top, "cat-file", "blob", f"{commit}:{rel}", binary=True)
    if not isinstance(blob, bytes):
        out.skip(spec, f"{repo_slug}/{rel}", "unreadable")
        return None
    if spec.allow_worktree:
        found = _worktree_doc(top, rel, spec, gate, out, repo_slug, blob)
        if found is not False:
            return found if isinstance(found, SourceDoc) else None
    date = _git(top, "log", "-1", "--format=%cs", commit, "--", rel)
    return SourceDoc(f"{repo_slug}/{rel}", repo_slug, rel, blob, spec, commit,
                     str(date) or None, "git", *checkout_scope(top))


def _tracked(top: Path, pattern: str) -> list[str]:
    out = _git(top, "ls-files", "-z", "--", f":(glob){pattern}", binary=True)
    if not isinstance(out, bytes):
        return []
    return sorted({p.decode("utf-8", "replace") for p in out.split(b"\0") if p})


def _repo_docs(spec: SourceSpec, manifest: Manifest, gate: Gate, out: Collected,
               ) -> Iterator[SourceDoc]:
    repo_dir = Path(str(spec.repo)).expanduser()
    repo_dir = repo_dir if repo_dir.is_absolute() else manifest.projects_root / repo_dir
    pre = gate.path_reason(repo_dir)  # before git or any file is touched
    if pre:
        out.skip(spec, str(spec.repo), pre)
        return
    top = git_toplevel(repo_dir) if repo_dir.exists() else None
    if top is None:
        out.skip(spec, str(spec.repo), "not_a_git_checkout")
        return
    reason = gate.checkout_reason(top)
    if reason:
        out.skip(spec, str(spec.repo), reason)
        return
    commit = _git(top, "rev-parse", "--verify", "HEAD")
    if not commit:
        out.skip(spec, str(spec.repo), "no_commits")
        return
    repo_slug = slug(top.name)
    for pattern in spec.paths:
        # allow_worktree paths are exact (validated): an untracked file is not listed by
        # ``git ls-files``, so the path itself is the candidate (gated in ``_committed``).
        matches = ([PurePosixPath(pattern).as_posix()] if spec.allow_worktree
                   else _tracked(top, pattern))
        if not matches:
            out.skip(spec, f"{repo_slug}/{pattern}", "missing")
        for rel in matches:
            doc = _committed(top, rel, spec, gate, out, repo_slug, str(commit))
            if doc is not None:
                yield doc


def _file_doc(spec: SourceSpec, manifest: Manifest, gate: Gate, out: Collected
              ) -> Iterator[SourceDoc]:
    path = Path(str(spec.file)).expanduser()
    path = path if path.is_absolute() else manifest.projects_root / path
    reason = gate.path_reason(path)
    if reason:
        out.skip(spec, str(spec.file), reason)
        return
    if path.is_symlink():
        out.skip(spec, str(spec.file), "symlink")
        return
    path = path.resolve()
    if not path.is_file():
        out.skip(spec, str(spec.file), "missing")
        return
    top = git_toplevel(path)
    if top is not None:
        restricted = gate.checkout_reason(top)
        if restricted:  # never fall back to a plain disk read inside a restricted checkout
            out.skip(spec, str(spec.file), restricted)
            return
        rel = _rel_to(path, top)
        commit = _git(top, "rev-parse", "--verify", "HEAD")
        doc = _committed(top, rel, spec, gate, out, slug(top.name), str(commit or ""))
        if doc is not None:
            yield doc
        return
    data, reason = _read_worktree(path.parent, path.name, gate)
    if data is None:
        out.skip(spec, str(spec.file), reason)
        return
    rel = _rel_to(path, manifest.projects_root)
    stamp = datetime.fromtimestamp(path.stat().st_mtime, UTC).strftime("%Y-%m-%d")
    parent = Path(rel).parent.as_posix()
    repo_slug = slug(manifest.projects_root.name if parent in ("", ".")
                     else parent.replace("/", "-"))
    yield SourceDoc(f"files/{rel}", repo_slug, rel, data, spec, None, stamp, "file")


def registry_content(manifest: Manifest, gate: Gate) -> str:
    """Apply the same checkout, symlink, commit and size rules to discovery metadata."""
    spec = SourceSpec(-1, file=str(manifest.registry), parser="registry")
    collected = Collected()
    doc = next(_file_doc(spec, manifest, gate, collected), None)
    if doc is None:
        raise ValueError("registry unavailable or excluded")
    return doc.content.decode("utf-8")


def pruned_glob(root: Path, pattern: str, gate: Gate, on_skip: Any = None) -> Iterator[Path]:
    """``root.glob(pattern)`` (``*``/``?``/``[]`` per segment, no ``**``) that never lists or
    descends into a restricted directory: the gate runs on every candidate *before* it is
    opened, so a restricted checkout's tree is not even enumerated."""
    parts = PurePosixPath(pattern).parts

    def walk(base: Path, idx: int) -> Iterator[Path]:
        if idx == len(parts):
            yield base
            return
        part = parts[idx]
        if any(ch in part for ch in "*?["):
            try:
                entries = sorted(base.iterdir())
            except OSError:
                return
            for entry in entries:
                if not fnmatch.fnmatchcase(entry.name, part):
                    continue
                if gate.path_reason(entry):
                    if on_skip is not None:
                        on_skip(entry)
                    continue
                yield from walk(entry, idx + 1)
            return
        nxt = base / part
        if gate.path_reason(nxt):
            if on_skip is not None:
                on_skip(nxt)
            return
        if nxt.exists():
            yield from walk(nxt, idx + 1)

    yield from walk(root, 0)


def _discovered(spec: SourceSpec, manifest: Manifest, gate: Gate, out: Collected,
                inactive: set[str]) -> Iterator[SourceDoc]:
    seen: set[str] = set()

    def skipped(path: Path) -> None:
        out.skip(spec, _rel_to(path, manifest.projects_root), "restricted_path")

    for pattern in spec.discover:
        for match in pruned_glob(manifest.projects_root, pattern, gate, skipped):
            if not match.is_file():
                continue
            top = git_toplevel(match)
            if top is None:
                out.skip(spec, _rel_to(match, manifest.projects_root), "not_a_git_checkout")
                continue
            reason = gate.checkout_reason(top)
            if reason:
                out.skip(spec, _rel_to(match, manifest.projects_root), reason)
                continue
            if slug(top.name) in inactive:
                out.skip(spec, _rel_to(match, manifest.projects_root), "registry_inactive")
                continue
            rel = _rel_to(match, top)
            key = f"{top}:{rel}"
            commit = _git(top, "rev-parse", "--verify", "HEAD")
            if not commit:
                out.skip(spec, _rel_to(match, manifest.projects_root), "no_commits")
                continue
            if key in seen:
                continue
            seen.add(key)
            doc = _committed(top, rel, spec, gate, out, slug(top.name), str(commit))
            if doc is not None:
                yield doc


def collect(manifest: Manifest, matcher: RestrictedMatcher, *,
            inactive_projects: set[str] | None = None) -> Collected:
    """Every manifest document that passes the gate (later sources never override)."""
    gate = Gate(manifest, matcher)
    out = Collected()
    keys: dict[str, str | None] = {}
    for spec in manifest.sources:
        if spec.repo:
            found = _repo_docs(spec, manifest, gate, out)
        elif spec.file:
            found = _file_doc(spec, manifest, gate, out)
        else:
            found = _discovered(spec, manifest, gate, out, inactive_projects or set())
        for doc in found:
            if doc.doc_key in keys:
                if keys[doc.doc_key] != doc.project_key:  # same name, different checkout
                    out.skip(spec, doc.doc_key, "doc_key_conflict")
                continue
            keys[doc.doc_key] = doc.project_key
            out.docs.append(doc)
    return out


__all__ = ["MAX_DOC_BYTES", "Collected", "Gate", "SourceDoc", "checkout_scope", "collect",
           "git_toplevel", "pruned_glob", "read_committed", "read_worktree_file", "slug"]
