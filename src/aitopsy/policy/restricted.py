"""Non-overridable restricted-workspace deny-list: tokenized path, worktree, remote and key match.

Some workspaces must never be read, mapped, federated, scored or delivered: client
engagements, confidential product repos, retired platforms and synthetic stress
harnesses. Their names are matched as *tokens* of path segments, git worktree pointers,
git remote URLs and project keys -- never as raw substrings, so a short client stem does
not match inside an unrelated word such as ``taxable``.

Three term shapes exist:

* ``segment`` -- the whole (lower-cased) path segment, punctuation included (``_vendor``);
* ``gram``    -- an exact token n-gram (``n <= 3``) of a segment, joined with ``-``;
* ``prefix``  -- a token n-gram starting with the stem (written ``stem*`` in config).

Public distributions ship no operator-specific terms. Configure
``[privacy].restricted_terms`` locally. A deployment may supply an additional
non-overridable floor. Digests are used for matching, never for secrecy.

Terms come in two classes. *Workspace* terms (retired platforms, reference clones,
synthetic harnesses) gate paths, worktrees, remotes and keys: such workspaces are never
read or mapped. *Confidential* terms (clients, confidential products) do that too and are
additionally stripped from any content that leaves the machine (e.g. registry sections in
``federate-specs``). Config-added terms are treated as confidential.

Every API answers with a reason code (``segment``/``worktree``/``remote``/``key``/
``tool_paths``) and never echoes the matched term.
"""

from __future__ import annotations

import hashlib
import os
import re
import unicodedata
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from aitopsy.deployment import RESTRICTIONS
from aitopsy.paths import workspace_path

_SALT = b"aitopsy.restricted.v1\x00"
MAX_GRAM = 3
TOOL_PATH_SHARE = 0.5

# Built-in floor: ``(term length, digest of the normalized term)`` (see the docstring).
# Lengths let every probe hash only candidates of a matching length.
Term = tuple[int, str]
_FLOOR_SEGMENTS = RESTRICTIONS.get("segments", frozenset())
_FLOOR_GRAMS = RESTRICTIONS.get("grams", frozenset())
_FLOOR_PREFIXES = RESTRICTIONS.get("prefixes", frozenset())
_FLOOR_CONFIDENTIAL = RESTRICTIONS.get("confidential", frozenset())
_SYNTHETIC_HARNESS_GRAMS = RESTRICTIONS.get("synthetic", frozenset())

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_SEP_RE = re.compile(r"[\\/]+")
_PATH_IN_TEXT_RE = re.compile(
    r"(?:(?<![\w.~-])(?:~|[A-Za-z]:)?[\\/](?:[\w.@+~-]+[\\/])*[\w.@+~-]+)"
)
_GITDIR_RE = re.compile(r"^\s*gitdir:\s*(?P<path>.+?)\s*$", re.MULTILINE)
_REMOTE_URL_RE = re.compile(r"^\s*url\s*=\s*(?P<url>\S+)\s*$", re.MULTILINE)
_MAX_GIT_FILE = 64 * 1024
MEMO_CAP = 65_536  # per-matcher verdict memo entries (cleared when full: memory stays bounded)


def term_digest(text: str) -> str:
    """Domain-separated SHA-256 of a normalized term (how the floor is stored)."""
    return hashlib.sha256(_SALT + _fold(text).encode("utf-8")).hexdigest()


def _fold(text: str) -> str:
    text = str(text)
    if text.isascii():  # NFKC leaves ASCII unchanged
        return text.strip().lower()
    return unicodedata.normalize("NFKC", text).strip().lower()


def tokens(segment: str) -> list[str]:
    return _TOKEN_RE.findall(_fold(segment))


def grams(segment: str, max_n: int = MAX_GRAM) -> Iterator[str]:
    """Every token n-gram (``n <= max_n``) of ``segment`` joined with ``-``."""
    toks = tokens(segment)
    for n in range(1, max_n + 1):
        for i in range(0, len(toks) - n + 1):
            yield "-".join(toks[i : i + n])


def path_segments(path: str) -> list[str]:
    return [s for s in _SEP_RE.split(str(path)) if s and s not in (".", "..")]


_ENCODED_PUNCT_RE = re.compile(r"[^a-z0-9]{2,}([a-z0-9]+)")


def _segment_candidates(folded: str) -> set[str]:
    """Exact-segment spellings: the segment, its ``-``-separated parts (``<slug>-<hash8>``
    project keys), and punctuation-led tokens of path-encoded store dirs (``--x`` -> ``_x``).
    """
    out = {folded, *(p for p in re.split(r"[-\s]+", folded) if p)}
    for tok in _ENCODED_PUNCT_RE.findall(folded):
        out.update({f"_{tok}", f".{tok}"})
    return out


def _by_length(terms: frozenset[Term]) -> dict[int, frozenset[str]]:
    grouped: dict[int, set[str]] = {}
    for length, digest in terms:
        grouped.setdefault(int(length), set()).add(digest)
    return {k: frozenset(v) for k, v in grouped.items()}


def _term(text: str) -> Term:
    return len(text), term_digest(text)


@dataclass(frozen=True, slots=True)
class RestrictedMatcher:
    """Floor digests plus user-local additive terms (plaintext, never committed)."""

    segments: frozenset[Term] = _FLOOR_SEGMENTS
    grams_: frozenset[Term] = _FLOOR_GRAMS
    prefixes: frozenset[Term] = _FLOOR_PREFIXES
    synthetic: frozenset[Term] = _SYNTHETIC_HARNESS_GRAMS
    confidential: frozenset[Term] = _FLOOR_CONFIDENTIAL  # prefix-matched content terms
    confidential_exact: frozenset[Term] = frozenset()  # exact grams / segments (config)
    _index: dict[str, dict[int, frozenset[str]]] = field(default_factory=dict, compare=False)
    # ``(kind, text) -> verdict`` of segment_hit / gram_hit: segments repeat across chats.
    _memo: dict[tuple[str, str], bool] = field(
        default_factory=dict, compare=False, repr=False)

    def __post_init__(self) -> None:
        self._index.update({
            "segments": _by_length(self.segments), "grams": _by_length(self.grams_),
            "prefixes": _by_length(self.prefixes), "synthetic": _by_length(self.synthetic),
            "confidential": _by_length(self.confidential),
            "confidential_exact": _by_length(self.confidential_exact),
        })

    @classmethod
    def with_terms(cls, extra: Iterable[str] = ()) -> RestrictedMatcher:
        """The floor plus ``extra`` (``stem*`` prefix, ``_seg`` / ``a.b`` exact segment)."""
        segments, grams_, prefixes = set(_FLOOR_SEGMENTS), set(_FLOOR_GRAMS), set(_FLOOR_PREFIXES)
        confidential, confidential_exact = set(_FLOOR_CONFIDENTIAL), set()
        for raw in extra:
            term = _fold(raw)
            if not term:
                continue
            if term.endswith("*"):
                stem = "-".join(tokens(term[:-1]))
                if len(stem) >= 2:
                    prefixes.add(_term(stem))
                    confidential.add(_term(stem))
                continue
            if re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", term):
                grams_.add(_term(term))
                confidential_exact.add(_term(term))
            else:
                segments.add(_term(term))
                confidential_exact.add(_term(term))
                joined = "-".join(tokens(term))
                if joined and "_" not in term[:1]:
                    grams_.add(_term(joined))
                    confidential_exact.add(_term(joined))
        return cls(frozenset(segments), frozenset(grams_), frozenset(prefixes),
                   confidential=frozenset(confidential),
                   confidential_exact=frozenset(confidential_exact))

    # -- primitive matches -------------------------------------------------------------
    def _hit(self, kind: str, text: str) -> bool:
        digests = self._index[kind].get(len(text))
        return digests is not None and term_digest(text) in digests

    def _remember(self, key: tuple[str, str], verdict: bool) -> bool:
        if len(self._memo) >= MEMO_CAP:
            self._memo.clear()
        self._memo[key] = verdict
        return verdict

    def gram_hit(self, gram: str) -> bool:
        key = ("g", gram)
        known = self._memo.get(key)
        if known is not None:
            return known
        return self._remember(key, self._gram_hit(gram))

    def _gram_hit(self, gram: str) -> bool:
        if self._hit("grams", gram):
            return True
        for length, digests in self._index["prefixes"].items():
            if len(gram) >= length and term_digest(gram[:length]) in digests:
                return True
        return False

    def segment_hit(self, segment: str) -> bool:
        if not (self.segments or self.grams_ or self.prefixes):
            return False
        key = ("s", segment)
        known = self._memo.get(key)
        if known is not None:
            return known
        return self._remember(key, self._segment_hit(segment))

    def _segment_hit(self, segment: str) -> bool:
        folded = _fold(segment)
        if not folded:
            return False
        if any(self._hit("segments", c) for c in _segment_candidates(folded)):
            return True
        return any(self.gram_hit(g) for g in grams(folded))

    def confidential_hit(self, text: str) -> bool:
        """True when any word/segment of ``text`` names a *confidential* term."""
        if not (self.confidential or self.confidential_exact):
            return False
        folded = _fold(text)
        if not folded:
            return False
        for seg in re.split(r"[\s/\\|,;()\[\]{}<>\"'`*]+", folded):
            if not seg:
                continue
            if any(self._hit("confidential_exact", c) for c in _segment_candidates(seg)):
                return True
            for gram in grams(seg):
                if self._hit("confidential_exact", gram):
                    return True
                for length, digests in self._index["confidential"].items():
                    if len(gram) >= length and term_digest(gram[:length]) in digests:
                        return True
        return False

    # -- public predicates -------------------------------------------------------------
    def match_path(self, path: str | os.PathLike[str]) -> bool:
        return any(self.segment_hit(seg) for seg in path_segments(os.fspath(path)))

    def match_key(self, key: str | None) -> bool:
        """Project keys / slugs (``<slug>-<hash8>``, ``__unknown__:<store>``, repo slugs)."""
        return bool(key) and any(self.segment_hit(part) for part in re.split(r"[:/\\]+", key))

    def match_remote(self, url: str) -> bool:
        """A git remote URL whose host or path names a restricted workspace."""
        text = str(url or "").strip()
        if not text:
            return False
        if "://" in text:
            parts = urlsplit(text)
            host, path = parts.hostname or "", parts.path
        elif re.match(r"^[\w.-]+@[\w.-]+:", text):
            host, path = text.split("@", 1)[1].split(":", 1)
        else:
            host, path = "", text
        repo_path = re.sub(r"\.git$", "", path.rstrip("/"))
        return any(self.segment_hit(s) for s in (*host.split("."), *path_segments(repo_path)))

    def synthetic_marker(self, text: str, head: int = 600) -> bool:
        """True when ``text``'s head carries a synthetic task-harness marker."""
        if not self.synthetic:
            return False
        return any(self._hit("synthetic", g) for g in grams(text[:head], max_n=2))

    def restricted_paths(self, text: str) -> tuple[int, int]:
        """``(path_mentions, restricted_mentions)`` of absolute paths inside ``text``."""
        found = _PATH_IN_TEXT_RE.findall(text or "")
        hits = sum(1 for p in found if self.match_path(p))
        return len(found), hits

    def workspace_reason(self, path: str | os.PathLike[str], *, check_git: bool = True
                         ) -> str | None:
        """``segment``/``worktree``/``remote`` when ``path`` is a restricted workspace."""
        text = os.fspath(path)
        if self.match_path(text):
            return "segment"
        if not check_git:
            return None
        main, remotes = git_identity(text)
        if main is not None and self.match_path(main):
            return "worktree"
        if any(self.match_remote(url) for url in remotes):
            return "remote"
        return None

    def tool_path_share(self, texts: Sequence[str]) -> float:
        """Share of path-bearing tool calls that touch a restricted path (0.0 when none)."""
        bearing = restricted = 0
        for text in texts:
            mentions, hits = self.restricted_paths(text)
            if mentions:
                bearing += 1
                restricted += 1 if hits else 0
        return restricted / bearing if bearing else 0.0


def _read_small(path: Path) -> str | None:
    try:
        if path.is_file() and path.stat().st_size <= _MAX_GIT_FILE:
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    return None


@lru_cache(maxsize=4096)
def git_identity(workspace: str) -> tuple[str | None, tuple[str, ...]]:
    """``(main_worktree_path, remote_urls)`` of the git checkout at ``workspace``.

    Follows a linked worktree's ``.git`` file (``gitdir: <main>/.git/worktrees/<name>``)
    to its main checkout. Only ``.git`` metadata is read -- never a tracked file.
    """
    base = workspace_path(workspace).expanduser()
    dot = base / ".git"
    git_dir: Path | None = None
    main: str | None = None
    if dot.is_dir():
        git_dir = dot
    elif dot.is_file():
        text = _read_small(dot) or ""
        match = _GITDIR_RE.search(text)
        if match:
            pointed = workspace_path(match["path"])
            pointed = Path(os.path.normpath(pointed if pointed.is_absolute() else base / pointed))
            common = _read_small(pointed / "commondir")
            git_dir = Path(os.path.normpath(pointed / common.strip())) if common else pointed
            if git_dir.name == ".git":
                main = str(git_dir.parent)
            elif "worktrees" in pointed.parts:
                idx = len(pointed.parts) - 1 - pointed.parts[::-1].index("worktrees")
                main = str(Path(*pointed.parts[: max(1, idx - 1)]))
    if git_dir is None:
        return None, ()
    config = _read_small(git_dir / "config") or ""
    return main, tuple(m["url"] for m in _REMOTE_URL_RE.finditer(config))


_DEFAULT = RestrictedMatcher()


def default_matcher() -> RestrictedMatcher:
    return _DEFAULT


def matcher_for(config: Any = None) -> RestrictedMatcher:
    """The floor plus ``config.privacy.restricted_terms`` (when a config is supplied)."""
    extra = tuple(getattr(getattr(config, "privacy", None), "restricted_terms", ()) or ())
    return _cached_matcher(extra) if extra else _DEFAULT


@lru_cache(maxsize=16)
def _cached_matcher(extra: tuple[str, ...]) -> RestrictedMatcher:
    return RestrictedMatcher.with_terms(extra)


__all__ = [
    "MAX_GRAM",
    "MEMO_CAP",
    "TOOL_PATH_SHARE",
    "RestrictedMatcher",
    "default_matcher",
    "git_identity",
    "grams",
    "matcher_for",
    "path_segments",
    "term_digest",
    "tokens",
]
