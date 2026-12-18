"""Git-HEAD codebase anchor resolution for liveness checks (``git_anchors.v1``).

Argv-only git (scrubbed ``GIT_*`` env, no lazy fetch/prompt/fsmonitor, bounded time/output);
inventory from ``ls-tree -rlz --full-tree <oid>``, raw blobs by validated OID. Rejected tokens
(absolute/drive/UNC/traversal/control/URI/shell/glob, checked before splitting), symlinks,
gitlinks, oversized/unparseable/ambiguous symbols and over-budget scans are ``unknown``
(never ``missing``); commands are inspected, never executed.
"""

from __future__ import annotations

import ast
import itertools
import os
import re
import subprocess
import threading
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

CHECKER_VERSION = "git_anchors.v1"
AnchorStatus = Literal["live", "missing", "unknown", "irrelevant"]

BLOB_PARSE_LIMIT = 1 << 20
SCAN_BUDGET = 64 << 20
TREE_OUTPUT_LIMIT = 64 << 20
GIT_TIMEOUT_S = 15.0
_SMALL_OUTPUT = 1 << 16

_OID_RE = re.compile(r"^(?:[0-9a-f]{40}|[0-9a-f]{64})$")
_SPECIAL_MODES = frozenset({"120000", "160000"})  # symlink, gitlink: never dereferenced
_REGULAR_MODES = frozenset({"100644", "100755"})
_EXTS = frozenset({
    "py", "pyi", "sh", "bash", "zsh", "ps1", "bat", "js", "mjs", "cjs", "ts", "tsx", "jsx", "md",
    "rst", "txt", "toml", "yaml", "yml", "json", "jsonl", "cfg", "ini", "sql", "rs", "go", "rb",
    "pl", "c", "h", "cc", "cpp", "hpp", "java", "kt", "lock", "html", "css", "scss", "vue", "tf",
    "svelte", "swift", "lua", "proto", "graphql", "xml", "csv",
})  # fmt: skip
_BARE_FILES = frozenset({"Makefile", "GNUmakefile", "Dockerfile", "Containerfile", "Justfile"})
_GENERIC = frozenset({
    "git", "python", "python3", "pytest", "make", "npm", "npx", "pnpm", "yarn", "uv", "pip",
    "pip3", "ls", "cd", "cat", "echo", "grep", "rg", "sed", "awk", "bash", "sh", "zsh", "node",
    "deno", "docker", "cargo", "go", "ruff", "mypy", "just", "rm", "cp", "mv", "mkdir", "curl",
    "wget", "sudo", "find", "head", "tail", "less", "vim", "code", "gh",
})  # fmt: skip
_INTERP_RE = re.compile(r"^(?:python(?:3(?:\.\d+)?)?|bash|sh|zsh|node|ruby|perl|pytest)$")
_INLINE_FLAGS = frozenset({"-c", "-e", "-lc", "-ic", "--eval"})
_PYTEST_VALUE_FLAGS = frozenset({"-k", "-m", "-p", "-c", "-o", "-W", "--deselect", "--rootdir"})
_SCHEME_RE = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*://")
_DRIVE_RE = re.compile(r"^[A-Za-z]:(?:[\\/]|$)")
_SHELL_RE = re.compile(r"[$`\x00-\x1f\x7f]|%[A-Za-z_]\w*%")  # expansions + control chars
_SPANREF_RE = re.compile(r":\d+-\d+#\d+-\d+@[0-9a-f]{8,64}$")  # evidence SpanRef, not a path
_VERSION_RE = re.compile(r"^[vV]?\d+(?:\.\d+)*(?:[-+][\w.]+)?$")
_IDENT = r"[A-Za-z_]\w*"
_QUAL_RE = re.compile(rf"^{_IDENT}(?:\.{_IDENT})*$")
_DEF_RE = re.compile(rf"^({_IDENT}(?:\.{_IDENT})*)\(\)$")
_LINE_RE = re.compile(r"^(.+?)(?::\d+){1,2}$")
_GH_LINE_RE = re.compile(r"^(.+?)#L\d+(?:-L?\d+)?$")
_BACKTICK_RE = re.compile(r"`([^`\n]{1,200})`")
_STRIP_HEAD, _STRIP_TAIL = "([{'\"<", ".,;:!?)]}'\">"
_GIT_BASE = ("git", "--no-pager", "--no-replace-objects", "-c", "core.fsmonitor=false",
             "-c", "protocol.allow=never", "-c", "core.untrackedCache=false")


class _GitFailure(Exception):
    """Git is missing or timed out (``args[0]`` is the fixed diagnostic code)."""


@dataclass
class _Cache:
    lock: threading.RLock = field(default_factory=threading.RLock)
    entries: dict[str, tuple[str, str, int]] | None = None  # path -> (mode, oid, size)
    dirs: set[str] = field(default_factory=set)
    specials: list[str] = field(default_factory=list)
    tree_error: bool = False
    used: int = 0
    parsed: dict[str, frozenset[str] | None] = field(default_factory=dict)
    index: tuple[dict[str, set[tuple[str, str]]], bool] | None = None  # (index, complete)


@dataclass(frozen=True)
class GitHead:
    """Trusted worktree root + exact ``HEAD`` OID (inventory cached lazily per head)."""

    root: Path | None
    oid: str | None
    error: str | None = None
    _cache: _Cache = field(default_factory=_Cache, compare=False, hash=False, repr=False)

    @property
    def available(self) -> bool:
        return self.root is not None and self.oid is not None and self.error is None


@dataclass(frozen=True, slots=True)
class _Anchor:
    kind: str  # reject | path | sym | mod | def | unsup
    value: str
    qual: str = ""
    strict: bool = True  # False: absence is unprovable (``unknown`` instead of ``missing``)


def _git(args: list[str], *, limit: int = _SMALL_OUTPUT, quiet: bool = False) -> bytes | None:
    """stdout of one argv git call, ``None`` on failure/overflow; missing/timeout raise unless
    ``quiet``. Caller ``GIT_*`` overrides (``GIT_DIR``, ``GIT_CONFIG_*``, ...) are scrubbed."""
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_NO_LAZY_FETCH="1", GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0",
               GIT_NO_REPLACE_OBJECTS="1", LC_ALL="C")
    try:
        proc = subprocess.Popen([*_GIT_BASE, *args], stdin=subprocess.DEVNULL,
                                stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, env=env)
    except OSError as exc:
        if quiet:
            return None
        raise _GitFailure("git_missing") from exc
    timer = threading.Timer(GIT_TIMEOUT_S, proc.kill)
    with proc:
        timer.start()
        try:
            data = proc.stdout.read(limit + 1) if proc.stdout is not None else b""
            overflow = len(data) > limit
            if overflow:
                proc.kill()
        finally:
            timer.cancel()
    if proc.returncode < 0 and not overflow and not quiet:
        raise _GitFailure("timeout")
    return None if overflow or proc.returncode != 0 else data


def open_head(workspace: Path) -> GitHead:
    """Trusted top-level + ``HEAD`` OID for ``workspace`` (never raises; see ``error``)."""
    try:
        ws = Path(workspace)
        top = _git(["-C", str(ws), "rev-parse", "--show-toplevel"]) if ws.is_dir() else None
        root = Path(top.decode("utf-8", "surrogateescape").rstrip("\r\n")) if top else None
        if root is None or not root.is_absolute() or not root.is_dir():
            return GitHead(None, None, "not_a_git_repo")
        out = _git(["-C", str(root), "rev-parse", "--verify", "--quiet", "HEAD^{commit}"])
    except _GitFailure as exc:
        return GitHead(None, None, str(exc.args[0]))
    oid = out.decode("ascii", "replace").strip() if out else ""
    return GitHead(root, oid) if _OID_RE.match(oid) else GitHead(root, None, "head_unavailable")


def _bad_piece(piece: str) -> bool:
    head = piece.split("::", 1)[0]
    return bool(piece) and (
        piece.startswith(("/", "\\", "~")) or "\\" in piece or bool(_DRIVE_RE.match(piece))
        or bool(_SCHEME_RE.search(piece)) or piece.lower().startswith("file:")
        or ".." in piece.split("/")
        or (any(c in head for c in "*?[]{}") and ("/" in head or "." in head))
    )


def _rejected(text: str) -> bool:
    """Absolute/drive/UNC/traversal/control/URI/shell-expansion/glob, checked unsplit."""
    words = (w.strip("'\"") for w in text.split())
    pieces = (p for w in words for p in (w, *w.split("=")[1:]))  # flag values too
    return bool(_SHELL_RE.search(text)) or any(map(_bad_piece, pieces))


def _path_anchor(word: str) -> _Anchor | None:
    strict = word.endswith("/")
    norm = "/".join(p for p in word.split("/") if p not in ("", "."))
    name = norm.rsplit("/", 1)[-1]
    ext = name.rsplit(".", 1)[-1].lower() if "." in name[1:] else ""
    if ext in _EXTS or name in _BARE_FILES:
        strict = True
    elif not norm or ("/" not in norm and not strict):
        return None
    return _Anchor("path", norm, strict=strict)


def _symbol_anchor(path: str, qual: str) -> _Anchor | None:
    qual, base = qual.strip("."), _path_anchor(path)
    if base is None or not _QUAL_RE.match(qual):
        return None
    if base.value.endswith(".py"):
        return _Anchor("sym", base.value, qual)
    return _Anchor("unsup", f"{base.value}#{qual}") if base.strict else None


def _parse_word(word: str, *, operand: bool = False) -> _Anchor | None:
    """One word; ``operand`` (a command's script argument) never yields a bare definition."""
    word = re.sub(r"^(?:\./)+", "", word)
    if not word or word.startswith("-") or _VERSION_RE.match(word) or word.lower() in _GENERIC:
        return None
    if _SPANREF_RE.search(word):
        return None
    if match := _GH_LINE_RE.match(word):
        return _path_anchor(match[1])
    if "#" in word:
        return _symbol_anchor(*word.split("#", 1))
    if "::" in word:
        path, qual = word.split("::", 1)
        return _symbol_anchor(path, re.sub(r"\[.*\]$", "", qual).replace("::", "."))
    if match := _DEF_RE.match(word):
        name, last = match[1], match[1].rsplit(".", 1)[-1]
        named = "." in name or "_" in last.strip("_") or last[:1].isupper()
        return _Anchor("def", name) if named and not operand else None  # ``print()`` is prose
    match = _LINE_RE.match(word)
    return _path_anchor(match[1] if match else word)


def _command_anchor(words: list[str]) -> _Anchor | None:
    """Script/module operand of a supported interpreter command (inspected, never run)."""
    head = words[0]
    if head == "uv" and len(words) > 2 and words[1] == "run":
        rest = list(itertools.dropwhile(lambda w: w.startswith("-"), words[2:]))
        if not rest or _INTERP_RE.match(rest[0]):
            return _command_anchor(rest) if rest else None
        return _parse_word(rest[0], operand=True)
    if not _INTERP_RE.match(head):
        return None if head.lower() in _GENERIC else _parse_word(head, operand=True)
    args, idx = words[1:], 0
    while idx < len(args):
        arg = args[idx]
        if head.startswith("python") and arg == "-m":
            mod = args[idx + 1] if idx + 1 < len(args) else ""
            return _Anchor("mod", mod) if _QUAL_RE.match(mod) else None
        if arg in _INLINE_FLAGS and head != "pytest":
            return None
        if not arg.startswith("-"):
            return _parse_word(arg, operand=True)
        idx += 2 if head == "pytest" and arg in _PYTEST_VALUE_FLAGS else 1
    return None


def _parse(token: str) -> _Anchor | None:
    text = token.strip()
    while len(text) >= 2 and text[0] == text[-1] and text[0] in "`'\"":
        text = text[1:-1].strip()
    if not text:
        return None
    if _rejected(text):
        return _Anchor("reject", text)
    return _command_anchor(text.split()) if " " in text else _parse_word(text)


def _inventory(head: GitHead) -> _Cache | None:
    cache = head._cache
    if cache.entries is None and not cache.tree_error:
        args = ["-C", str(head.root), "ls-tree", "-rlz", "--full-tree", str(head.oid)]
        raw = _git(args, limit=TREE_OUTPUT_LIMIT, quiet=True)
        if raw is None:
            cache.tree_error = True
            return None
        entries: dict[str, tuple[str, str, int]] = {}
        for rec in raw.split(b"\0"):
            meta, _, name = rec.partition(b"\t")
            parts = meta.decode("ascii", "replace").split()
            if len(parts) != 4 or not name:
                continue
            mode, _kind, oid, size = parts
            path = name.decode("utf-8", "surrogateescape")
            entries[path] = (mode, oid, int(size) if size.isdigit() else -1)
            if mode in _SPECIAL_MODES:
                cache.specials.append(path)
            cache.dirs.update(path.rsplit("/", i)[0] for i in range(1, path.count("/") + 1))
        cache.entries = entries
    return cache if cache.entries is not None else None


def _path_status(cache: _Cache, path: str, strict: bool) -> AnchorStatus:
    if any(path == s or path.startswith(s + "/") for s in cache.specials):
        return "unknown"
    if (entry := (cache.entries or {}).get(path)) is not None:
        return "live" if entry[0] in _REGULAR_MODES else "unknown"
    return "live" if path in cache.dirs else ("missing" if strict else "unknown")


def _python_defs(raw: bytes) -> frozenset[str] | None:
    """Qualified class/def names (+ module-level assignment targets); ``None`` = unparseable."""
    try:
        tree = ast.parse(raw)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    out: set[str] = set()

    def walk(nodes: list[ast.stmt], prefix: str) -> None:
        for node in nodes:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                out.add(prefix + node.name)
                walk(node.body, f"{prefix}{node.name}.")
                continue
            if not prefix and isinstance(node, ast.Assign | ast.AnnAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                out.update(t.id for t in targets if isinstance(t, ast.Name))
            blocks = [getattr(node, n, None) for n in ("body", "orelse", "finalbody")]
            blocks += [h.body for h in getattr(node, "handlers", None) or ()]
            for block in blocks:
                if isinstance(block, list):
                    walk(block, prefix)

    walk(tree.body, "")
    return frozenset(out)


def _defs_for(head: GitHead, cache: _Cache, path: str) -> frozenset[str] | None:
    if path not in cache.parsed:
        mode, oid, size = (cache.entries or {})[path]
        result: frozenset[str] | None = None
        fits = 0 <= size <= BLOB_PARSE_LIMIT and cache.used + size <= SCAN_BUDGET
        if mode in _REGULAR_MODES and fits and _OID_RE.match(oid):
            cache.used += size
            args = ["-C", str(head.root), "cat-file", "blob", oid]
            raw = _git(args, limit=BLOB_PARSE_LIMIT, quiet=True)
            result = _python_defs(raw) if raw is not None else None
        cache.parsed[path] = result
    return cache.parsed[path]


def _index(head: GitHead, cache: _Cache) -> tuple[dict[str, set[tuple[str, str]]], bool]:
    """Unqualified + qualified name -> definitions across every tracked regular ``.py``."""
    if cache.index is None:
        index: dict[str, set[tuple[str, str]]] = defaultdict(set)
        complete = True
        for path, (mode, _oid, _size) in sorted((cache.entries or {}).items()):
            if not path.endswith(".py") or mode not in _REGULAR_MODES:
                continue
            defs = _defs_for(head, cache, path)
            complete = complete and defs is not None
            for qual in defs or ():
                index[qual].add((path, qual))
                index[qual.rsplit(".", 1)[-1]].add((path, qual))
        cache.index = (dict(index), complete)
    return cache.index


def _module_status(cache: _Cache, module: str) -> AnchorStatus:
    rel, first, seen_root = module.replace(".", "/"), module.split(".", 1)[0], False
    for base in ("", "src/"):
        for cand in (f"{base}{rel}.py", f"{base}{rel}/__init__.py", f"{base}{rel}/__main__.py"):
            if (status := _path_status(cache, cand, True)) != "missing":
                return status
        seen_root = seen_root or f"{base}{first}" in cache.dirs or (
            f"{base}{first}.py" in (cache.entries or {}))
    return "missing" if seen_root else "irrelevant"  # external module (e.g. ``-m pytest``)


def _resolve(head: GitHead, cache: _Cache, anchor: _Anchor) -> AnchorStatus:
    if anchor.kind == "path":
        return _path_status(cache, anchor.value, anchor.strict)
    if anchor.kind == "mod":
        return _module_status(cache, anchor.value)
    if anchor.kind == "sym":
        status = _path_status(cache, anchor.value, True)
        if status != "live" or anchor.value not in (cache.entries or {}):
            return "missing" if status == "live" else status  # a directory is not a module
        defs = _defs_for(head, cache, anchor.value)
        return "unknown" if defs is None else ("live" if anchor.qual in defs else "missing")
    index, complete = _index(head, cache)
    hits = index.get(anchor.value, set())
    # exactly one definition is live; several are ambiguous; none is missing only if provable
    return "live" if len(hits) == 1 else ("unknown" if hits or not complete else "missing")


def check_anchor(head: GitHead, token: str) -> AnchorStatus:
    """Classify ``token`` against the captured ``HEAD`` tree (never executes anything)."""
    anchor = _parse(token)
    if anchor is None:
        return "irrelevant"
    if anchor.kind in ("reject", "unsup") or not head.available:
        return "unknown"
    with head._cache.lock:
        cache = _inventory(head)
        return "unknown" if cache is None else _resolve(head, cache, anchor)


def anchor_identity(token: str) -> str | None:
    """Canonical identity for dedup/hashing (line suffixes dropped); ``None`` = irrelevant."""
    anchor = _parse(token)
    if anchor is None:
        return None
    return f"{anchor.kind}:{anchor.value}" + (f"#{anchor.qual}" if anchor.kind == "sym" else "")


def repo_literals(text: str) -> list[str]:
    """Repo-shaped literals in prose: backticked code spans plus path/symbol-like words."""
    found: set[str] = set()
    spans = (span.strip() for span in _BACKTICK_RE.findall(text))
    found.update(sp for sp in spans if sp and not _rejected(sp) and _parse(sp) is not None)
    for raw in _BACKTICK_RE.sub(" ", text).split():
        word = raw.lstrip(_STRIP_HEAD)
        while word and word[-1] in _STRIP_TAIL and not word.endswith("()"):
            word = word[:-1]
        anchor = _parse(word) if word and not _rejected(word) else None
        if anchor is not None and (anchor.kind != "path" or anchor.strict):
            found.add(word)
    return sorted(found)


__all__ = [
    "BLOB_PARSE_LIMIT", "CHECKER_VERSION", "SCAN_BUDGET", "AnchorStatus", "GitHead",
    "anchor_identity", "check_anchor", "open_head", "repo_literals",
]
