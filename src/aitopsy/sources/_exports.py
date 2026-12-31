"""Shared discovery and loading for official web-export adapters.

Exports (ChatGPT, Claude, Grok, ...) arrive as user downloads: ``.zip``/``.tgz``
archives, plain ``conversations.json`` files, or already-unpacked folders. Discovery
only looks at the *top level* of the inbox/extra roots, configured roots, and each
profile's ``Downloads``/``Desktop`` (bounded entry count), identifies the provider by
archive member names or a 64 KiB JSON peek, and never extracts anything: archives
are unpacked later, safely, by :mod:`aitopsy.snapshot.archive_unpack`.

Discovery order (:func:`iter_top_level`, :func:`path_provider`): names are listed and
sorted; names no export can have (``.txt``, images, ...) are dropped; entries the scan's
filter refuses (exclusions, restricted workspaces) are dropped unread; only then do the
caps apply, and a cap that leaves candidates uninspected is reported as a bound, never
dropped silently. Inside an admitted folder the same filter prunes excluded and
restricted members before any name is collected or JSON peeked. Every inspection is
shared by all built-ins during one scan (:mod:`aitopsy.discovery.session`).

One export can span several JSON members: periods in distinct folders, or a base file
next to numbered parts (``conversations.json`` + ``conversations-001.json``). Every
member of that *group* counts (:meth:`ExportAdapter.export_members`). Members decode one
at a time through a two-entry cache, a damaged member or entry is reported unreadable by
name (one accounting row each) while its siblings still count, and conversation identity
is resolved over the whole group (:meth:`ExportAdapter.list_group`).
"""

from __future__ import annotations

import itertools
import os
import re
import tarfile
import zipfile
import zlib
from collections import Counter, deque
from collections.abc import Callable, Hashable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar, TypeVar

from aitopsy.discovery.roots import EXPORT_DROP_DIRS, PathFilter, home_roots
from aitopsy.discovery.session import memoized, refuse, report_bound
from aitopsy.domain.source import DiscoveryRoots, NativeChatRef, Snapshot
from aitopsy.errors import UsageError
from aitopsy.snapshot.archive_unpack import (
    UnpackLimits,
    detect_export_provider,
    list_member_names,
)
from aitopsy.sources._base import ARCHIVE_SUFFIXES, BaseAdapter
from aitopsy.sources._util import canonical, json_pointer, load_json, sha256_hex

# Candidate entries (after irrelevant names and refused paths are dropped) inspected in one
# drop folder; more are reported as a bound, never dropped silently.
MAX_TOP_LEVEL_ENTRIES = 500
# Names read from one drop folder before sorting (a larger folder is reported as a bound).
MAX_LISTED_ENTRIES = 50_000
# Signature-relevant member names collected below one unpacked folder.
MAX_DIR_NAMES = 2_000
# Entries examined below one unpacked folder: the work bound of its inspection.
MAX_DIR_ENTRIES = 20_000
# TAR members streamed per archive for its names (a ZIP lists its whole central directory,
# up to the unpack bound).
MAX_ARCHIVE_NAMES = 5_000
PEEK_BYTES = 64 * 1024
# Kinds of drop-folder entries: folders, archives and plain JSON can be web exports;
# ``.jsonl``/``.ndjson``/``.md`` files can be normalized transcripts (extra roots only).
EXPORT_ENTRIES = "export"
TRANSCRIPT_ENTRIES = "transcript"
TRANSCRIPT_SUFFIXES = (".jsonl", ".ndjson", ".md")
_KIND_LABEL = {EXPORT_ENTRIES: "web-export", TRANSCRIPT_ENTRIES: "transcript"}
# Every export signature needle and main-file name contains one of these, so names without
# them never decide :func:`detect_export_provider` (asserted by the unit tests).
_SIGNATURE_MARKS = (".json", ".html", "perplexity")
_ARCHIVE_ERRORS = (UsageError, OSError, EOFError, ValueError, tarfile.TarError,
                   zipfile.BadZipFile, zlib.error)
# Renamed-export fallback: at most this many unnamed JSON members are peeked (past it the
# snapshot is reported unreadable instead of being searched).
MAX_PEEK_MEMBERS = 64
# Decoded export members kept in each adapter's cache (most recently used).
MEMBER_CACHE_SIZE = 2
_MEMBER_ERRORS = (OSError, ValueError, RecursionError)
_NUMBERED = re.compile(r"-(\d+)\.json$", re.IGNORECASE)
_STAGED = re.compile(r"snap-[0-9a-f]{20}")
_K = TypeVar("_K", bound=Hashable)

_KEY = r'(?<!\\)"{}"\s*:'
_PEEK_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("chatgpt", ("mapping",)),
    ("claude", ("chat_messages",)),
    ("grok", ("responses", "conversation")),
)
_GEMINI_RES = tuple(re.compile(_KEY.format(k)) for k in ("header", "title", "time"))
_GEMINI_MARKER = '"Gemini Apps"'
_PEEK_RES = {
    provider: tuple(re.compile(_KEY.format(re.escape(k))) for k in keys)
    for provider, keys in _PEEK_RULES
}


def peek_provider(path: str | os.PathLike[str], limit: int = PEEK_BYTES) -> str | None:
    """Identify a plain JSON export from its first ``limit`` bytes (keys, not values).

    Gemini Takeout activity files share Google's generic My Activity keys, so they
    additionally need the ``"Gemini Apps"`` product marker.
    """
    try:
        with open(path, "rb") as handle:
            return provider_from_peek(handle.read(limit))
    except OSError:
        return None


def provider_from_peek(data: bytes) -> str | None:
    """Apply the same JSON signatures to a bounded file or archive-member prefix."""
    text = data.decode("utf-8", errors="replace")
    for provider, patterns in _PEEK_RES.items():
        if all(p.search(text) for p in patterns):
            return provider
    if all(p.search(text) for p in _GEMINI_RES) and _GEMINI_MARKER in text:
        return "gemini"
    return None


def _key(path: str | os.PathLike[str]) -> str:
    return os.path.normcase(os.path.abspath(os.fspath(path)))


def signature_name(name: str) -> bool:
    """True for a member name that could take part in an export signature."""
    lower = name.lower()
    return any(mark in lower for mark in _SIGNATURE_MARKS)


def archive_listing(path: str | os.PathLike[str]) -> tuple[tuple[str, ...], bool]:
    """``(signature-relevant member names, complete)`` of an archive, never extracting.

    A ZIP's central directory is read whole anyway, so every name up to the unpack bound
    (:class:`~aitopsy.snapshot.archive_unpack.UnpackLimits` ``max_members``) is listed; TAR
    members are streamed, at most :data:`MAX_ARCHIVE_NAMES`. Irrelevant names (images,
    attachments) are dropped before anything is kept. An unreadable archive lists
    nothing. Shared by every built-in during one scan.
    """

    def compute() -> tuple[tuple[str, ...], bool]:
        try:
            limit = UnpackLimits().max_members if zipfile.is_zipfile(path) else (
                MAX_ARCHIVE_NAMES)
            names = list_member_names(path, limit=limit + 1)
        except _ARCHIVE_ERRORS:
            return (), True
        complete = len(names) <= limit
        return tuple(n for n in names[:limit] if signature_name(n)), complete

    return memoized(("archive", _key(path)), compute)


def archive_provider(path: str | os.PathLike[str]) -> str | None:
    """Provider of an export archive from its member names (a bound is reported when the
    listing stopped early without an answer)."""
    names, complete = archive_listing(path)
    provider = detect_export_provider(list(names))
    if provider is None and not complete:
        report_bound(path, f"this archive lists more members than the {MAX_ARCHIVE_NAMES} "
                     "read without an export file name among them, so it may be an "
                     "unrecognized web export; stage it with `aitopsy import-export`, or "
                     "exclude it with [sources].exclude")
    return provider


@dataclass(frozen=True, slots=True)
class FolderListing:
    """Signature-relevant file names below an unpacked folder (see :func:`folder_listing`)."""

    names: tuple[str, ...]  # POSIX paths relative to the folder, breadth-first, name order
    complete: bool  # False when a bound stopped the inspection
    examined: int  # directory entries examined


def folder_listing(root: Path, *, path_filter: PathFilter | None = None,
                   max_depth: int | None = None) -> FolderListing:
    """Signature-relevant file names up to ``max_depth`` folders below ``root``.

    Breadth-first with names sorted per folder (deterministic). Folders and files the
    filter excludes (or that name a restricted workspace) are never listed or kept,
    symlinks are never followed, and irrelevant names never count: the inspection stops
    after :data:`MAX_DIR_NAMES` relevant names or :data:`MAX_DIR_ENTRIES` examined
    entries, with ``complete=False``.
    """
    if max_depth is None:
        # A staged Takeout member lives under files/Takeout/My Activity/Gemini Apps/.
        max_depth = 4 if _STAGED.fullmatch(root.name) else 2
    admit = None if path_filter is None else path_filter.member_admitter(root)
    names: list[str] = []
    examined = 0
    queue: deque[tuple[Path, str, int]] = deque([(root, "", 0)])
    while queue:
        directory, prefix, depth = queue.popleft()
        try:
            with os.scandir(directory) as handle:
                entries = sorted(handle, key=lambda e: e.name)
        except OSError:
            continue
        for entry in entries:
            examined += 1
            if examined > MAX_DIR_ENTRIES:
                return FolderListing(tuple(names), False, MAX_DIR_ENTRIES)
            rel = prefix + entry.name
            try:
                if entry.is_symlink():
                    continue
                is_dir = entry.is_dir(follow_symlinks=False)
                is_file = not is_dir and entry.is_file(follow_symlinks=False)
            except OSError:
                continue
            if is_dir:
                if depth < max_depth and (admit is None or admit(rel)):
                    queue.append((Path(entry.path), rel + "/", depth + 1))
            elif is_file and signature_name(rel) and (admit is None or admit(rel)):
                if len(names) >= MAX_DIR_NAMES:
                    return FolderListing(tuple(names), False, examined)
                names.append(rel)
    return FolderListing(tuple(names), True, examined)


def dir_provider(root: Path, *, path_filter: PathFilter | None = None) -> str | None:
    """Provider of an unpacked export folder (member names, else a bounded JSON peek).

    Only admitted members count (:func:`folder_listing`). Without an export file name,
    at most :data:`MAX_PEEK_MEMBERS` JSON members are peeked, in listing order: the same
    bound as the renamed-export fallback of :meth:`ExportAdapter.export_members`, which
    would refuse a larger unnamed set anyway. Either bound reached without an answer is
    reported (no-op outside a scan).
    """
    listing = folder_listing(root, path_filter=path_filter)
    provider = detect_export_provider(list(listing.names))
    if provider:
        return provider
    jsons = [name for name in listing.names if name.lower().endswith(".json")]
    for name in jsons[:MAX_PEEK_MEMBERS]:
        found = peek_provider(root / name)
        if found:
            return found
    if _STAGED.fullmatch(root.name) and any(
        name.lower().endswith("/threads.json") for name in jsons
    ):
        return "perplexity"
    if len(jsons) > MAX_PEEK_MEMBERS:
        more = "" if listing.complete else " or more"
        report_bound(root, f"this folder holds {len(jsons)}{more} JSON files and no export "
                     f"file name; only the first {MAX_PEEK_MEMBERS} (in name order) were "
                     "checked for a renamed web export. Move a renamed export into its own "
                     "folder or stage it with `aitopsy import-export`, or exclude this "
                     "folder with [sources].exclude")
    elif not listing.complete:
        report_bound(root, f"folder inspection stopped after {listing.examined} entries "
                     f"({MAX_DIR_ENTRIES} examined or {MAX_DIR_NAMES} export-relevant names "
                     "at most) without finding an export file name; stage an export it "
                     "holds with `aitopsy import-export`, or exclude this folder with "
                     "[sources].exclude")
    return None


def path_provider(path: Path, *, path_filter: PathFilter | None = None) -> str | None:
    """Provider of one drop-folder entry: a folder (:func:`dir_provider`), an archive
    (member names) or a plain JSON file (64 KiB peek). Memoized per scan, so every
    built-in asking about the same entry costs one inspection."""
    target = Path(path)

    def compute() -> str | None:
        lower = target.name.lower()
        try:
            if target.is_dir():
                return dir_provider(target, path_filter=path_filter)
            if lower.endswith(ARCHIVE_SUFFIXES):
                return archive_provider(target)
            if lower.endswith(".json"):
                return peek_provider(target)
        except OSError:
            return None
        return None

    return memoized(("provider", _key(target), id(path_filter)), compute)


def _accepts(kind: str, entry: os.DirEntry[str]) -> bool:
    name = entry.name.lower()
    if kind == TRANSCRIPT_ENTRIES:
        return name.endswith(TRANSCRIPT_SUFFIXES) and entry.is_file(follow_symlinks=False)
    if entry.is_dir(follow_symlinks=False):
        return True
    return name.endswith((*ARCHIVE_SUFFIXES, ".json")) and entry.is_file(follow_symlinks=False)


def _top_level(directory: str | os.PathLike[str], kind: str,
               path_filter: PathFilter | None) -> tuple[Path, ...]:
    if path_filter is not None and path_filter.excludes(directory):
        refuse(directory, path_filter.restricted_path(directory))  # never listed
        return ()
    try:
        with os.scandir(directory) as handle:
            raw = list(itertools.islice(handle, MAX_LISTED_ENTRIES + 1))
    except OSError:
        return ()
    if len(raw) > MAX_LISTED_ENTRIES:
        del raw[MAX_LISTED_ENTRIES:]
        report_bound(directory, f"this folder holds more than {MAX_LISTED_ENTRIES} entries "
                     f"and only {MAX_LISTED_ENTRIES} were listed, so {_KIND_LABEL[kind]} "
                     "sources among the rest may be missing; stage exports with `aitopsy "
                     "import-export`, or exclude this folder with [sources].exclude")
    raw.sort(key=lambda e: e.name)
    kept: list[Path] = []
    candidates = 0
    first_skipped = ""
    for entry in raw:
        if entry.name.startswith("."):
            continue
        try:
            if entry.is_symlink() or not _accepts(kind, entry):
                continue
        except OSError:
            continue
        path = Path(entry.path)
        if path_filter is not None and not path_filter.allows(path):
            refuse(path, path_filter.refusal(path) == "restricted")
            continue
        candidates += 1
        if len(kept) < MAX_TOP_LEVEL_ENTRIES:
            kept.append(path)
        elif not first_skipped:
            first_skipped = entry.name
    if candidates > len(kept):
        report_bound(directory, f"{_KIND_LABEL[kind]} discovery inspected the first "
                     f"{MAX_TOP_LEVEL_ENTRIES} of {candidates} candidate entries of this "
                     f"folder in name order; position {MAX_TOP_LEVEL_ENTRIES + 1} "
                     f"({first_skipped!r}) and later were not inspected. Stage exports with "
                     "`aitopsy import-export`, or exclude unrelated folders with "
                     "[sources].exclude")
    return tuple(kept)


def iter_top_level(
    directory: str | os.PathLike[str],
    *,
    kind: str = EXPORT_ENTRIES,
    path_filter: PathFilter | None = None,
) -> Iterator[Path]:
    """Sorted, bounded, non-recursive listing of the entries ``kind`` could accept.

    Nothing is opened. Names are read (at most :data:`MAX_LISTED_ENTRIES`) and sorted;
    dot-names, symlinks and special files are skipped; names ``kind`` can never accept are
    dropped (``export``: folders, archives, ``.json`` files; ``transcript``:
    ``.jsonl``/``.ndjson``/``.md`` files); entries ``path_filter`` refuses are dropped
    and recorded. Only then does :data:`MAX_TOP_LEVEL_ENTRIES` apply, and candidates past
    it are reported as a bound (first skipped position and name). One listing per folder,
    kind and filter serves every built-in during a scan.
    """
    key = ("top", _key(directory), kind, id(path_filter))
    return iter(memoized(key, lambda: _top_level(directory, kind, path_filter)))


def export_search_dirs(roots: DiscoveryRoots) -> list[Path]:
    dirs = [*roots.extra_roots, *roots.roots]
    for home in home_roots(roots):
        dirs.extend(str(Path(home) / d) for d in EXPORT_DROP_DIRS)
    out: dict[str, Path] = {}
    for d in dirs:
        if d:
            out.setdefault(os.path.normcase(os.path.abspath(d)), Path(d))
    return list(out.values())


def member_key(rel: str) -> tuple[int, str, bool, int, str, str]:
    """Natural order of export members: shallowest first, then folder, then a base file
    before its numbered parts (``-2`` before ``-10``, compared as digit strings), then
    name."""
    folder, _sep, name = rel.rpartition("/")
    part = _NUMBERED.search(name)
    digits = part[1].lstrip("0") if part else ""
    return (rel.count("/"), folder, part is not None, len(digits), digits, rel)


@dataclass(slots=True)
class GroupEntry:
    """One listed conversation of an export group: where it is and what it declares."""

    rel: str
    index: int
    declared: str | None
    title: str | None
    project: str | None
    digest: str | None = None  # content digest, computed only when identity needs it


class ExportAdapter(BaseAdapter):
    """Base for official web exports; subclasses set ``provider`` and ``export_file``.

    Adapters whose members hold a plain list of conversations (Claude, Grok) implement
    :meth:`group_entry` (and :meth:`group_conversations`/:meth:`group_pointer` when the
    member shape differs) and get :meth:`list_group` and :meth:`group_conversation`.
    """

    provider: ClassVar[str]
    export_file: ClassVar[str] = "conversations.json"
    freeze_patterns: ClassVar[tuple[str, ...]] = ("*.json",)

    def candidate_paths(self, roots: DiscoveryRoots) -> Iterator[Path]:
        for directory in export_search_dirs(roots):
            for path in iter_top_level(directory, path_filter=self._path_filter):
                if path_provider(path, path_filter=self._path_filter) == self.provider:
                    yield path

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        if path_provider(path, path_filter=self._path_filter) == self.provider:
            return f"{self.provider}-export-v1", True, ()
        return None, False, (f"{self.provider} export signature not found",)

    def export_members(self, snapshot: Snapshot, basename: str | None = None) -> list[str]:
        """Names of every export JSON of the group, decode-free and deterministic.

        The exact basename and its numbered parts (``conversations-000.json`` ...) at any
        depth: one export may hold several periods in distinct folders, or a base file
        next to numbered parts, and all of them count. Without such names, a snapshot
        holding a single JSON file (a renamed plain export) is accepted as-is; otherwise
        the JSON members whose bounded peek identifies this provider are (a renamed export
        staged next to unrelated metadata; at most :data:`MAX_PEEK_MEMBERS` are peeked).
        Natural order (:func:`member_key`), so callers can load and release one member at
        a time through :meth:`load_export_rel`.
        """
        wanted = (basename or self.export_file).lower()
        stem, _, ext = wanted.rpartition(".")
        part_re = re.compile(rf"{re.escape(stem)}-\d+\.{re.escape(ext)}") if stem else None
        files = self.files(snapshot)
        matches: list[str] = []
        for rel, _path in files:
            name = rel.rsplit("/", 1)[-1].lower()
            if name == wanted or (part_re is not None and part_re.fullmatch(name)):
                matches.append(rel)
        if not matches:
            jsons = [(rel, path) for rel, path in files if rel.lower().endswith(".json")]
            if len(jsons) == 1:
                matches = [jsons[0][0]]
            elif len(jsons) <= MAX_PEEK_MEMBERS:
                matches = [rel for rel, path in jsons if peek_provider(path) == self.provider]
        if not matches:
            raise FileNotFoundError(f"{wanted} not found in snapshot {snapshot.snapshot_id}")
        return sorted(matches, key=member_key)

    def load_export_shards(
        self, snapshot: Snapshot, basename: str | None = None
    ) -> list[tuple[str, Any]]:
        """Eagerly load every export member (all resident at once; prefer streaming
        :meth:`export_members` + :meth:`load_export_rel` for large archives)."""
        return [(rel, self.load_export_rel(snapshot, rel))
                for rel in self.export_members(snapshot, basename)]

    def load_export_rel(self, snapshot: Snapshot, rel: str) -> Any:
        """Load one specific JSON file inside a snapshot through a bounded member cache.

        At most :data:`MEMBER_CACHE_SIZE` decoded members stay resident, least recently
        used evicted first; ``rel`` must be a member the snapshot's manifest lists.
        """
        cache: dict[str, Any] = self.__dict__.setdefault("_rel_cache", {})
        key = f"{snapshot.snapshot_id}:{rel}"
        if key in cache:
            cache[key] = cache.pop(key)  # most recently used last
            return cache[key]
        path = self.frozen_path(snapshot, rel)
        if path is None:
            raise FileNotFoundError(f"{rel} not found in snapshot {snapshot.snapshot_id}")
        loaded = load_json(path)
        while len(cache) >= MEMBER_CACHE_SIZE:
            cache.pop(next(iter(cache)))
        cache[key] = loaded
        return loaded

    # -- export groups of plain conversation lists (Claude, Grok) ---------------------
    def group_conversations(self, rel: str, data: Any) -> list[Any]:
        """The conversation list of one decoded member (``ValueError``: none)."""
        if not isinstance(data, list):
            raise ValueError(f"{rel}: expected a list of conversations")
        return data

    def group_entry(self, item: Any) -> tuple[str | None, str | None, str | None] | None:
        """``(declared id, title, project hint)`` of one listed item; ``None`` when the
        item is not a conversation (it is then reported unreadable)."""
        raise NotImplementedError

    def group_pointer(self, index: int) -> str:
        """JSON pointer of conversation ``index`` inside its member."""
        return json_pointer(index)

    def member_conversations(self, snapshot: Snapshot, rel: str) -> list[Any]:
        return self.group_conversations(rel, self.load_export_rel(snapshot, rel))

    def manifest_order(self, ref: NativeChatRef) -> Any:
        """Members in natural order, native id within one: each member decodes once per
        pass, and a single-file export keeps its native-id order."""
        return (member_key(ref.locator.partition("#")[0]), ref.native_id)

    def list_group(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        """Refs of every conversation in every member of the export group.

        Members decode one at a time (only the bounded member cache stays resident). A
        member that does not decode, or does not hold a conversation list, is reported
        unreadable by name and an item that is not a conversation by ``<member>#<pointer>``
        (one accounting row each, never the content), while every intact sibling counts.
        Identity is resolved over the whole group (:func:`resolve_identities`): declared
        ids are kept unless *different* conversations claim them, a missing id becomes
        ``anon-<sha16>``, and exact copies anywhere in the group keep one identity (the
        manifest keeps the first one in member order). Content digests are computed only
        for missing and clashing ids, in at most one more streamed pass over the members
        holding them.
        """
        try:
            members = self.export_members(snapshot)
        except _MEMBER_ERRORS as exc:
            return [], [f"{self.export_file}: {type(exc).__name__}"]
        entries: list[GroupEntry] = []
        unreadable: list[str] = []
        for rel in members:
            try:
                convs = self.member_conversations(snapshot, rel)
            except _MEMBER_ERRORS:
                unreadable.append(rel)
                continue
            for index, item in enumerate(convs):
                entry = self._group_entry(rel, index, item)
                if entry is None:
                    unreadable.append(f"{rel}#{self.group_pointer(index)}")
                else:
                    entries.append(entry)
            del convs
        natives = self._group_identities(snapshot, entries)
        refs = [
            self.ref(snapshot, natives[k], f"{e.rel}#{self.group_pointer(e.index)}",
                     e.title, e.project)
            for k, e in enumerate(entries)
        ]
        return refs, unreadable

    def group_conversation(self, snapshot: Snapshot, ref: NativeChatRef) -> tuple[str, int, Any]:
        """``(member, index, conversation)`` a manifest ref names: its own member, decoded
        through the member cache (never a search of the snapshot)."""
        rel, parts = parse_locator(ref.locator)
        tail = parts[-1] if parts else ""
        if not (tail.isascii() and tail.isdigit()):
            raise ValueError(f"not a conversation locator: {ref.locator!r}")
        index = int(tail)
        convs = self.member_conversations(snapshot, rel)
        if index >= len(convs) or self.group_entry(convs[index]) is None:
            raise ValueError(f"{rel}: no conversation at {self.group_pointer(index)}")
        return rel, index, convs[index]

    def _group_entry(self, rel: str, index: int, item: Any) -> GroupEntry | None:
        found = self.group_entry(item)
        if found is None:
            return None
        declared, title, project = found
        digest = None
        if not declared:
            try:
                digest = content_digest(item)
            except (ValueError, RecursionError):
                return None
        return GroupEntry(rel, index, declared or None, title, project, digest)

    def _group_identities(self, snapshot: Snapshot, entries: list[GroupEntry]) -> list[str]:
        """Native id of every entry, resolved over the whole group."""
        names = [e.declared or f"anon-{str(e.digest)[:16]}" for e in entries]
        claims = Counter(names)
        todo: dict[str, list[GroupEntry]] = {}
        for entry, name in zip(entries, names, strict=True):
            if entry.digest is None and claims[name] > 1:  # clashing declared ids only
                todo.setdefault(entry.rel, []).append(entry)
        self._digest_entries(snapshot, todo)
        single = len({e.rel for e in entries}) <= 1

        def digest(k: int) -> str:
            entry = entries[k]
            if entry.digest is None:  # adversarial leftovers only (a suffix hitting an id)
                self._digest_entries(snapshot, {entry.rel: [entry]})
            return str(entry.digest)

        def position(k: int) -> str:
            entry = entries[k]
            return str(entry.index) if single else f"{entry.rel}#{entry.index}"

        ids = resolve_identities([(k, e.declared) for k, e in enumerate(entries)],
                                 digest, position)
        return [ids[k] for k in range(len(entries))]

    def _digest_entries(self, snapshot: Snapshot, todo: Mapping[str, list[GroupEntry]]) -> None:
        """Content digests of ``todo`` entries, one member at a time (in member order)."""
        for rel in sorted(todo, key=member_key):
            try:
                convs: list[Any] | None = self.member_conversations(snapshot, rel)
            except _MEMBER_ERRORS:
                convs = None
            for entry in todo[rel]:
                digest = None
                if convs is not None and entry.index < len(convs):
                    try:
                        digest = content_digest(convs[entry.index])
                    except (ValueError, RecursionError):
                        digest = None
                # A member that no longer decodes keeps distinct, positional identities.
                entry.digest = digest or sha256_hex(f"unresolved\0{rel}\0{entry.index}")
            convs = None

    def load_export_json(self, snapshot: Snapshot, basename: str | None = None) -> tuple[str, Any]:
        """Load the export's main JSON from a frozen/unpacked snapshot (cached per snapshot).

        Matches the exact basename at any depth (shallowest wins); a snapshot holding a
        single JSON file (a renamed plain export) is accepted as-is.
        """
        wanted = (basename or self.export_file).lower()
        cache: dict[str, tuple[str, Any]] = self.__dict__.setdefault("_export_cache", {})
        key = f"{snapshot.snapshot_id}:{wanted}"
        if key in cache:
            return cache[key]
        files = self.files(snapshot)
        matches = [(rel, p) for rel, p in files if rel.rsplit("/", 1)[-1].lower() == wanted]
        if not matches:
            jsons = [(rel, p) for rel, p in files if rel.lower().endswith(".json")]
            matches = jsons if len(jsons) == 1 else []
        if not matches:
            raise FileNotFoundError(f"{wanted} not found in snapshot {snapshot.snapshot_id}")
        rel, path = min(matches, key=lambda item: (item[0].count("/"), item[0]))
        loaded = (rel, load_json(path))
        cache.clear()  # keep at most one parsed export in memory
        cache[key] = loaded
        return loaded


def parse_locator(locator: str) -> tuple[str, list[str]]:
    """Split ``rel#/a/b`` into ``(rel, ["a", "b"])`` (JSON-pointer unescaped)."""
    rel, _, pointer = locator.partition("#")
    pointer = pointer.split("?", 1)[0]
    parts = [p.replace("~1", "/").replace("~0", "~") for p in pointer.split("/")[1:]]
    return rel, parts


def content_digest(conv: Any) -> str:
    """SHA-256 of a conversation's canonical JSON (key order never matters)."""
    return sha256_hex(canonical(conv))


def resolve_identities(
    declared: Sequence[tuple[_K, str | None]],
    digest: Callable[[_K], str],
    position: Callable[[_K], str] = str,
) -> dict[_K, str]:
    """``key -> native id`` for the conversations of one export group.

    The same rules as the ChatGPT adapter: a declared id is kept as is; a conversation
    without one is identified by its content (``anon-<sha256[:16]>``); an id claimed by
    *different* conversations gains a content-digest suffix on every claimant
    (``<id>@<sha256[:12]>``), while exact copies (same ``digest``) keep one shared
    identity, so the manifest keeps one of them. ``digest`` is asked only for
    conversations without an id and for clashing ids (each key at most once), and the
    result does not depend on archive order. A suffixed id that still clashes with a
    declared one (adversarial input) is told apart by its ``position``.
    """
    memo: dict[_K, str] = {}

    def dig(key: _K) -> str:
        if key not in memo:
            memo[key] = digest(key)
        return memo[key]

    ids = {key: name if name else f"anon-{dig(key)[:16]}" for key, name in declared}
    for _round in range(2):
        claims: dict[str, list[_K]] = {}
        for key, name in ids.items():
            claims.setdefault(name, []).append(key)
        clashes = [group for group in claims.values()
                   if len(group) > 1 and len({dig(k) for k in group}) > 1]
        for group in clashes:
            for key in group:
                ids[key] = (f"{ids[key]}@{dig(key)[:12]}" if _round == 0
                            else f"{ids[key]}@{position(key)}")
        if not clashes:
            break
    return ids


def export_identities(
    declared: Sequence[tuple[int, str | None]], conversation: Callable[[int], Any]
) -> dict[int, str]:
    """``index -> native id`` for the conversations of one export file (canonical-JSON
    content digests; see :func:`resolve_identities`)."""
    return resolve_identities(declared, lambda index: content_digest(conversation(index)))


__all__ = [
    "EXPORT_ENTRIES",
    "MAX_ARCHIVE_NAMES",
    "MAX_DIR_ENTRIES",
    "MAX_DIR_NAMES",
    "MAX_LISTED_ENTRIES",
    "MAX_PEEK_MEMBERS",
    "MAX_TOP_LEVEL_ENTRIES",
    "MEMBER_CACHE_SIZE",
    "TRANSCRIPT_ENTRIES",
    "TRANSCRIPT_SUFFIXES",
    "ExportAdapter",
    "FolderListing",
    "GroupEntry",
    "archive_listing",
    "archive_provider",
    "content_digest",
    "dir_provider",
    "export_identities",
    "export_search_dirs",
    "folder_listing",
    "iter_top_level",
    "member_key",
    "parse_locator",
    "path_provider",
    "peek_provider",
    "provider_from_peek",
    "resolve_identities",
    "signature_name",
]
