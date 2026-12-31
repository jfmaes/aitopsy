"""Normalized fallback transcripts dropped into the inbox (JSONL or Markdown).

Only ``DiscoveryRoots.extra_roots`` (the export inbox / CLI-supplied paths) are
searched, top level only, so arbitrary user files elsewhere are never claimed. Only
``.jsonl``/``.ndjson``/``.md`` names count toward that listing's cap, and entries the
scan's filter refuses are never sniffed (see :func:`~aitopsy.sources._exports.iter_top_level`).

* JSONL: each line ``{conversation_id|conv_id|session_id, role, content|text,
  ts|timestamp}``; lines are grouped per conversation id (missing id -> one chat per
  file). Native id: ``"<file>:<conversation id>"``.
* Markdown: ``## User`` / ``## Assistant`` / ``## System`` headings or
  ``**User:**``-style lines start turns; one chat per file (``"<file>:md"``).

Files that identify as a ChatGPT/Claude/Grok export are left to those adapters.
Gemini Takeout and Perplexity exports (archives, folders or plain JSON found in the
export search dirs) are decoded by :mod:`aitopsy.sources.export_decoders`; a blob of
those providers whose layout is not recognized is reported ``DETECTED_UNSUPPORTED``
rather than as an empty ``READY`` store.

Exports are untrusted: every ``user``-role turn is tagged ``human_pasted`` with
``untrusted_export`` metadata (never ``human_typed``), so a crafted export cannot
masquerade as a locally typed terminal instruction that later becomes a rule.

A JSONL row (or Perplexity entry) that declares a thinking type, a true hidden or
thought flag, a private channel or a hidden visibility, or whose content blocks are all
private reasoning, stays one record that is ``THINKING`` (assistant reasoning) or
``META``, flagged ``hidden`` (a hidden user row becomes ``harness_injected``). Visible
rows carry only their visible content blocks.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.discovery.roots import PathFilter
from aitopsy.discovery.session import memoized
from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import DiscoveryRoots, NativeChatRef, Snapshot, SourceDescriptor
from aitopsy.sources import _visibility as vis
from aitopsy.sources import export_decoders as dec
from aitopsy.sources._base import ARCHIVE_SUFFIXES, BaseAdapter, make_record
from aitopsy.sources._exports import (
    MAX_PEEK_MEMBERS,
    TRANSCRIPT_ENTRIES,
    TRANSCRIPT_SUFFIXES,
    archive_listing,
    export_search_dirs,
    folder_listing,
    iter_top_level,
    path_provider,
    peek_provider,
)
from aitopsy.sources._util import (
    author_for_role,
    canonical,
    content_privacy,
    flatten_content,
    iso_ts,
    iter_jsonl,
    json_pointer,
    load_json,
)

_CONV_KEYS = ("conversation_id", "conv_id", "session_id")
_HEADING = re.compile(
    r"^(?:#{2,3}\s*(?P<h>user|assistant|system|human|ai)\b[^\n]*"
    r"|\*\*(?P<b>user|assistant|system|human|ai):\*\*[ \t]*(?P<rest>[^\n]*))$",
    re.IGNORECASE,
)
_PROBE_LINES = 5
_PEEK = 64 * 1024
_UNTRUSTED = {"untrusted_export": True}


def export_author(role: str | None) -> AuthorKind:
    """Conservative authorship for untrusted exports: a "user" turn is never typed."""
    author = author_for_role(role)
    return AuthorKind.HUMAN_PASTED if author is AuthorKind.HUMAN_TYPED else author


def row_privacy(row: Any, content: Any) -> str | None:
    """What a turn row declares about its visibility (``None``: visible).

    The row's own flags, channel, visibility or thinking type; a row whose content
    blocks are all private reasoning is reasoning as a whole. Words in the text are
    never read.
    """
    return vis.strongest(vis.declared_privacy(row), content_privacy(content))


def _archive_has_main(path: Path, provider: str) -> bool:
    names, _complete = archive_listing(path)  # main files are signature-relevant names
    return any(dec.is_main_file(provider, n.replace("\\", "/")) for n in names)


def _folder_has_main(path: Path, provider: str, path_filter: PathFilter | None) -> bool:
    """A main file among the admitted members :func:`dir_provider` inspected (excluded
    and restricted members never count; bounded and pruned like the provider check)."""

    def compute() -> bool:
        listing = folder_listing(path, path_filter=path_filter)
        if any(dec.is_main_file(provider, rel) for rel in listing.names):
            return True
        # A staged single-file Takeout can be recognized by content under a new name.
        jsons = [n for n in listing.names if n.lower().endswith(".json")]
        return provider == "gemini" and any(
            peek_provider(path / rel) == provider for rel in jsons[:MAX_PEEK_MEMBERS]
        )

    key = ("main", os.path.normcase(os.path.abspath(path)), provider, id(path_filter))
    return memoized(key, compute)


def _export_provider(rel: str, path: Path) -> str | None:
    if not rel.lower().endswith(".json"):
        return None
    for provider in dec.DECODERS:
        if dec.is_main_file(provider, rel):
            return provider
    found = peek_provider(path)
    return found if found in dec.DECODERS else None


def _conv_key(obj: dict[str, Any]) -> str:
    for key in _CONV_KEYS:
        if obj.get(key) not in (None, ""):
            return str(obj[key])
    return "default"


def _looks_jsonl(path: Path) -> bool:
    """Valid JSON lines must all be normalized turns; unparseable lines are tolerated
    here (they surface later as ``unreadable`` manifest entries)."""
    seen = 0
    for *_pos, obj in iter_jsonl(path):
        if obj is None:
            continue
        if not (isinstance(obj, dict) and "role" in obj and ("content" in obj or "text" in obj)):
            return False
        seen += 1
        if seen >= _PROBE_LINES:
            break
    return seen > 0


def _looks_markdown(path: Path) -> bool:
    try:
        with path.open("rb") as handle:
            text = handle.read(_PEEK).decode("utf-8", errors="replace")
    except OSError:
        return False
    return any(_HEADING.match(line.strip()) for line in text.splitlines())


def markdown_turns(data: bytes) -> list[tuple[str, int, int, str]]:
    """Split Markdown bytes into ``(role, byte_start, byte_end, text)`` turns."""
    turns: list[tuple[str, int, int, list[str]]] = []
    offset = 0
    for raw in data.splitlines(keepends=True):
        line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
        match = _HEADING.match(line.strip())
        if match:
            role = (match["h"] or match["b"]).lower()
            rest = [match["rest"]] if match["rest"] else []
            turns.append((role, offset, offset + len(raw), rest))
        elif turns:
            role, start, _end, body = turns[-1]
            body.append(line)
            turns[-1] = (role, start, offset + len(raw), body)
        offset += len(raw)
    return [(r, s, e, "\n".join(b).strip()) for r, s, e, b in turns]


class GenericExportAdapter(BaseAdapter):
    descriptor = SourceDescriptor(
        adapter_id="generic_export",
        display_name="Generic normalized transcript (JSONL/Markdown)",
        surface="web_export",
        store_globs=("*.jsonl", "*.md"),
        supported_schema_versions=(
            "generic-jsonl-v1", "generic-md-v1", "gemini-takeout-v1", "perplexity-export-v1"
        ),
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = ("*.jsonl", "*.md", "*.json")

    @staticmethod
    def _schema(path: Path) -> str | None:
        """Normalized-transcript schema of a ``.jsonl``/``.ndjson``/``.md`` file (sniffed
        once per scan); anything else (exports included) is not a transcript."""
        name = path.name.lower()
        if not name.endswith(TRANSCRIPT_SUFFIXES) or not path.is_file():
            return None

        def sniff() -> str | None:
            if name.endswith((".jsonl", ".ndjson")) and _looks_jsonl(path):
                return "generic-jsonl-v1"
            if name.endswith(".md") and _looks_markdown(path):
                return "generic-md-v1"
            return None

        return memoized(("transcript", os.path.normcase(os.path.abspath(path))), sniff)

    def candidate_paths(self, roots: DiscoveryRoots) -> Iterator[Path]:
        seen: set[str] = set()
        current = self._path_filter
        for directory in roots.extra_roots:
            for path in iter_top_level(directory, kind=TRANSCRIPT_ENTRIES, path_filter=current):
                if self._schema(path):
                    seen.add(str(path))
                    yield path
        for directory in export_search_dirs(roots):
            for path in iter_top_level(directory, path_filter=current):
                if str(path) not in seen and path_provider(
                    path, path_filter=current
                ) in dec.DECODERS:
                    seen.add(str(path))
                    yield path

    def _provider_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        provider = path_provider(path, path_filter=self._path_filter)
        if provider not in dec.DECODERS:
            return None, False, ()
        version = f"{provider}-takeout-v1" if provider == "gemini" else f"{provider}-export-v1"
        if path.is_dir():
            ok = _folder_has_main(path, provider, self._path_filter)
        elif path.name.lower().endswith(ARCHIVE_SUFFIXES):
            ok = _archive_has_main(path, provider)
        else:
            try:
                ok = bool(dec.DECODERS[provider](load_json(path)))
            except (OSError, ValueError):
                ok = False
        if ok:
            return version, True, ()
        return None, False, (f"unsupported {provider} export layout: no decodable conversations",)

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        version = self._schema(path)
        if version:
            return version, True, ()
        version, ok, diags = self._provider_schema(path)
        if version or diags:
            return version, ok, diags
        return None, False, ("not a normalized JSONL/Markdown transcript",)

    def _decoded(self, snapshot: Snapshot, rel: str, path: Path, provider: str) -> list:
        cache: dict[str, list] = self.__dict__.setdefault("_decoded_cache", {})
        key = f"{snapshot.snapshot_id}:{rel}"
        if key not in cache:
            cache.clear()  # at most one parsed export in memory
            cache[key] = dec.DECODERS[provider](load_json(path))
        return cache[key]

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        for rel, path in self.files(snapshot):
            lower = rel.lower()
            provider = _export_provider(rel, path)
            if provider:
                try:
                    chats = self._decoded(snapshot, rel, path, provider)
                except (OSError, ValueError) as exc:
                    unreadable.append(f"{rel}: {exc}")
                    continue
                if not chats:
                    unreadable.append(f"{rel}: unsupported {provider} export layout")
                for chat in chats:
                    refs.append(self.ref(snapshot, f"{rel}:{chat.native_id}",
                                         f"{rel}#export={provider}:{chat.native_id}", chat.title))
                continue
            if lower.endswith(".md"):
                title = None
                for line in path.read_text("utf-8", errors="replace").splitlines():
                    if line.startswith("# "):
                        title = line[2:].strip()
                        break
                refs.append(self.ref(snapshot, f"{rel}:md", f"{rel}#md", title))
                continue
            if not lower.endswith((".jsonl", ".ndjson")):
                continue
            seen: dict[str, None] = {}
            for line_no, _s, _e, _raw, obj in iter_jsonl(path):
                if not isinstance(obj, dict):
                    unreadable.append(f"{rel}#L{line_no}")
                    continue
                seen.setdefault(_conv_key(obj), None)
            for cid in seen:
                refs.append(self.ref(snapshot, f"{rel}:{cid}", f"{rel}#conv={cid}"))
        return refs, unreadable

    def _path_for(self, snapshot: Snapshot, rel: str) -> Path:
        path = self.frozen_path(snapshot, rel)
        if path is None:
            raise FileNotFoundError(f"{rel} not in snapshot {snapshot.snapshot_id}")
        return path

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, _, selector = ref.locator.partition("#")
        path = self._path_for(snapshot, rel)
        if selector.startswith("export="):
            yield from self._read_export(snapshot, rel, path, selector[len("export="):])
            return
        if selector == "md":
            data = path.read_bytes()
            for seq, (role, start, end, text) in enumerate(markdown_turns(data)):
                yield make_record(
                    seq=seq,
                    locator=f"{rel}#B{start}-{end}",
                    role=role,
                    author=export_author(role),
                    text=text,
                    raw=data[start:end],
                    byte_start=start,
                    byte_end=end,
                    meta={"format": "markdown", **_UNTRUSTED},
                )
            return
        cid = selector.partition("=")[2]
        seq = 0
        for line_no, start, end, raw, obj in iter_jsonl(path):
            if not isinstance(obj, dict) or _conv_key(obj) != cid:
                continue
            content = obj.get("content", obj.get("text"))
            privacy = row_privacy(obj, content)
            text = content if isinstance(content, str) else flatten_content(
                content, include_private=privacy is not None)[0]
            role = str(obj.get("role") or "system")
            extra = {k: v for k, v in obj.items() if k not in ("content", "text")}
            author, kind, hidden = export_author(role), MessageKind.TEXT, {}
            if privacy is not None:
                author, kind, hidden = vis.privatize(author, privacy)
            yield make_record(
                seq=seq,
                locator=f"{rel}#L{line_no}",
                role=role,
                author=author,
                text=text,
                ts=iso_ts(obj.get("ts", obj.get("timestamp"))),
                raw=raw,
                kind=kind,
                byte_start=start,
                byte_end=end,
                meta={"format": "jsonl", "fields": sorted(extra), **_UNTRUSTED, **hidden},
            )
            seq += 1


    def _read_export(
        self, snapshot: Snapshot, rel: str, path: Path, selector: str
    ) -> Iterator[dict[str, Any]]:
        provider, _, native = selector.partition(":")
        if provider not in dec.DECODERS:
            return
        chat = next((c for c in self._decoded(snapshot, rel, path, provider)
                     if c.native_id == native), None)
        for seq, turn in enumerate(chat.turns if chat else ()):
            author = export_author(turn.role)
            kind = MessageKind.META if turn.role == "system" else MessageKind.TEXT
            hidden: dict[str, Any] = {}
            if turn.privacy is not None:
                author, kind, hidden = vis.privatize(author, turn.privacy)
            yield make_record(
                seq=seq,
                locator=f"{rel}#{json_pointer(*turn.pointer)}",
                role=turn.role,
                author=author,
                text=turn.text,
                ts=turn.ts,
                raw=canonical({"role": turn.role, "text": turn.text, "ts": turn.ts}),
                kind=kind,
                meta={"format": f"{provider}_export", "harness": f"{provider}_export",
                      **_UNTRUSTED, **hidden},
            )


__all__ = ["GenericExportAdapter", "export_author", "markdown_turns"]
