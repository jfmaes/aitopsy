"""Claude Desktop local agent ("Cowork") sessions under ``Claude/local-agent-mode-sessions``.

Store: ``<config>/Claude/local-agent-mode-sessions`` on each profile (``AppData/Roaming``
on Windows, ``Library/Application Support`` on macOS, ``.config`` on Linux). Below it,
only this shape is admitted (configured exclusions and restricted-workspace terms apply
before a folder is listed, links are never followed):

* ``<account>/<workspace>/local_<id>/audit.jsonl`` -- the desktop's event log:
  ``{type, session_id, uuid, message: {role, content}, timestamp?}`` messages beside
  ``system``/``status``/``result`` records (never read as messages);
* ``<account>/<workspace>/local_<id>/.claude/projects/<encoded cwd>/<session uuid>.jsonl``
  -- the Claude Code transcript of the same session (``sessionId``/``cwd`` per line).

Nothing else is read or frozen: not ``.claude.json``, settings, credentials, tasks,
todos, logs, uploads, outputs, subagent transcripts or the separate
``claude-code-sessions`` area (pointers and metadata only; never a message source). The
sibling ``local_<id>.json`` is read once at snapshot time and only ``cliSessionId``,
``cwd`` and ``createdAt`` are kept (its ``sessionId`` must name the folder; the generated
title is dropped).

One CLI session of one local folder is one chat (native id ``<account>/<workspace>/
local_<id>/<session id>``): audit messages are grouped by ``session_id`` and joined with
the nested ``<session id>.jsonl``; a different session id is a different chat, and audit
messages without a session id join the session only when the folder holds exactly one
(else they form their own chat). Either log alone is enough. Both are decoded by the
Claude Code transport decoder (thinking, tool arguments, system and unknown blocks stay
private or typed), and :mod:`aitopsy.sources.claude_desktop_merge` collapses only proven
mirrors. Audit messages of a child conversation (``parent_tool_use_id``) stay flagged as
sidechain (peer agent) records.

The workspace comes from the native ``cwd`` of the transcript; the sibling ``cwd`` is used
only when no native line records one and the sibling's ``cliSessionId`` names this
session (or the folder holds one session). Folder names (account, workspace, encoded cwd,
``local_<id>``) are never a project identity.
"""

from __future__ import annotations

import os
import re
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.discovery.session import report_bound
from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import (
    NativeChatRef,
    Snapshot,
    SnapshotSpec,
    SourceDescriptor,
    StoreCandidate,
    StoreStatus,
)
from aitopsy.sources import _session_snapshot as css
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import iter_jsonl, sample_jsonl_keys, store_id_for
from aitopsy.sources.claude_code import ClaudeCodeAdapter
from aitopsy.sources.claude_desktop_merge import Entry, merge

AUDIT_NAME = "audit.jsonl"
LOCAL_PREFIX = "local_"
SCHEMA = "local-agent-v1"
DOC_SCHEMA = "claude_desktop.session-metadata.v1"
PATTERNS = (f"*/*/{LOCAL_PREFIX}*/{AUDIT_NAME}", f"*/*/{LOCAL_PREFIX}*/.claude/projects/*/*.jsonl")
UNBOUND = "~unbound"
MAX_MEMBERS = 200_000
SAMPLE_LOGS = 8
_SESSION_FILE_RE = re.compile(
    r"[0-9A-Fa-f]{8}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{4}-[0-9A-Fa-f]{12}\.jsonl")
_MESSAGE_TYPES = frozenset({"user", "assistant"})
_RECORD_KEYS = frozenset({"type", "message", "session_id", "sessionId", "uuid"})
_NESTED = (".claude", "projects")
_DECODER = ClaudeCodeAdapter()  # the trusted Claude transport decoder (blocks, privacy)


def _shape(rel: str) -> bool:
    """Prefixes of ``<a>/<w>/local_<id>/{audit.jsonl,.claude/projects/<enc>/<uuid>.jsonl}``."""
    parts = rel.split("/")
    n = len(parts)
    if n > 7 or any(p in ("", ".", "..") for p in parts):
        return False
    if n >= 3 and (not parts[2].startswith(LOCAL_PREFIX) or parts[2].endswith(".json")):
        return False
    if n == 4:
        return parts[3] in (AUDIT_NAME, _NESTED[0])
    if n >= 5 and (parts[3], parts[4]) != _NESTED:
        return False
    if n == 7:
        return bool(_SESSION_FILE_RE.fullmatch(parts[6]))
    return True


def _kind(rel: str) -> str | None:
    """``audit`` / ``nested`` for a session log member, else ``None``."""
    parts = rel.split("/")
    if not _shape(rel):
        return None
    if len(parts) == 4 and parts[3] == AUDIT_NAME:
        return "audit"
    if len(parts) == 7:
        return "nested"
    return None


@dataclass(slots=True)
class _Local:
    rel: str  # "<account>/<workspace>/local_<id>"
    logs: list[tuple[str, Path, int]] = field(default_factory=list)


def _walk(root: Path, member: Callable[[str], bool] | None,
          refused: list[tuple[str, str]] | None = None) -> Iterator[_Local]:
    """Local session folders holding at least one admitted log (lstat only, no reads)."""
    def ok(rel: str) -> bool:
        return _shape(rel) and (member is None or member(rel))

    def refuse(rel: str, reason: str) -> None:
        if refused is not None:
            refused.append((rel, reason))

    def regular(path: Path, rel: str, local: _Local) -> None:
        try:
            st = os.lstat(path)
        except FileNotFoundError:
            return
        except OSError:
            refuse(rel, "unreadable")
            return
        if stat.S_ISLNK(st.st_mode):
            refuse(rel, css.LINK)
        elif not stat.S_ISREG(st.st_mode):
            refuse(rel, "not_a_file")
        else:
            local.logs.append((rel, path, st.st_size))

    def folder(path: Path, rel: str) -> bool:
        try:
            st = os.lstat(path)
        except OSError:
            return False
        if stat.S_ISLNK(st.st_mode):
            refuse(rel, css.LINK)
            return False
        return stat.S_ISDIR(st.st_mode)

    examined = 0
    for account in css.sorted_entries(root):
        if not ok(account.name) or not folder(Path(account.path), account.name):
            continue
        for workspace in css.sorted_entries(account.path):
            w_rel = f"{account.name}/{workspace.name}"
            if not ok(w_rel) or not folder(Path(workspace.path), w_rel):
                continue
            for entry in css.sorted_entries(workspace.path):
                examined += 1
                if examined > MAX_MEMBERS:
                    report_bound(root, f"stopped after {MAX_MEMBERS} local agent sessions")
                    return
                l_rel = f"{w_rel}/{entry.name}"
                if (not entry.name.startswith(LOCAL_PREFIX) or entry.name.endswith(".json")
                        or not ok(l_rel) or not folder(Path(entry.path), l_rel)):
                    continue
                local = _Local(l_rel)
                if ok(f"{l_rel}/{AUDIT_NAME}"):
                    regular(Path(entry.path) / AUDIT_NAME, f"{l_rel}/{AUDIT_NAME}", local)
                base = Path(entry.path)
                p_rel = l_rel
                nested_ok = True
                for name in _NESTED:
                    base, p_rel = base / name, f"{p_rel}/{name}"
                    if not ok(p_rel) or not folder(base, p_rel):
                        nested_ok = False
                        break
                for enc in css.sorted_entries(base) if nested_ok else ():
                    e_rel = f"{p_rel}/{enc.name}"
                    if not ok(e_rel) or not folder(Path(enc.path), e_rel):
                        continue
                    for log in css.sorted_entries(enc.path):
                        f_rel = f"{e_rel}/{log.name}"
                        if _SESSION_FILE_RE.fullmatch(log.name) and ok(f_rel):
                            regular(Path(log.path), f_rel, local)
                if local.logs:
                    yield local


def _sibling(root: Path, local_rel: str, member: Callable[[str], bool] | None
             ) -> dict[str, Any]:
    """Allow-listed facts of ``local_<id>.json`` (never its title or other keys)."""
    rel = f"{local_rel}.json"
    if member is not None and not member(rel):
        return {"metadata": "excluded"}
    obj, status = css.read_companion(root / rel)
    if obj is None:
        return {"metadata": status}
    name = local_rel.rsplit("/", 1)[-1]
    declared = obj.get("sessionId")
    if declared is not None and declared != name:
        return {"metadata": "session_mismatch"}  # it describes another folder: unused
    out: dict[str, Any] = {"metadata": "ok"}
    cli = vis.bounded_id(obj.get("cliSessionId"))
    if cli:
        out["cli_session_id"] = cli
    workspace = css.workspace_value(obj.get("cwd"))
    if workspace:
        out["workspace"] = workspace
    created = css.time_value(obj.get("createdAt"))
    if created:
        out["created_at"] = created
    return out


@dataclass(slots=True)
class _Folder:
    audit: str | None = None
    nested: dict[str, list[str]] = field(default_factory=dict)  # session id -> rels
    sessions: tuple[str, ...] | None = None  # resolved lazily (reads the audit log once)
    unbound: bool = False


@dataclass(frozen=True, slots=True)
class _Index:
    document: dict[str, Any]
    folders: dict[str, _Folder]
    stray: tuple[str, ...]


def _message(obj: Any) -> bool:
    return (isinstance(obj, dict) and obj.get("type") in _MESSAGE_TYPES
            and isinstance(obj.get("message"), dict))


def _audit_line(obj: Any) -> str | bool | None:
    """Session id of an audit message, ``None`` for a message without a usable id or a
    damaged line (attributed like an unbound message), ``False`` for other records."""
    if _message(obj):
        return vis.bounded_id(obj.get("session_id"))
    if isinstance(obj, dict) and isinstance(obj.get("type"), str) and (
            obj["type"] not in _MESSAGE_TYPES):
        return False  # system / status / result / progress records are not messages
    return None


def _decode(obj: Any, rel: str, line_no: int, start: int, end: int, raw: bytes,
            *, audit: bool) -> Entry | None:
    """One log line as an :class:`Entry` (``None``: not a message of this decoder)."""
    prefix = f"{rel}#L{line_no}"
    if not isinstance(obj, dict) or not isinstance(obj.get("type"), str) or (
            obj["type"] in _MESSAGE_TYPES and not _message(obj)):
        marker = make_record(seq=0, locator=prefix, role=None, author=AuthorKind.SYSTEM,
                             text="", raw=raw, kind=MessageKind.META, byte_start=start,
                             byte_end=end, meta={"unparseable": True})
        return Entry("audit" if audit else "native", None, None, [marker], [""])
    if audit and obj["type"] not in _MESSAGE_TYPES:
        return None  # system / status / result / progress records are not messages
    records = list(_DECODER._records(obj, 0, prefix, raw, start, end, None))
    if not records:
        return None
    child = audit and vis.bounded_id(obj.get("parent_tool_use_id")) is not None
    for rec in records:
        rec["meta"]["harness"] = "claude_desktop"
        if child:
            rec["meta"]["is_sidechain"] = True
    uuid = obj.get("uuid") if obj["type"] in _MESSAGE_TYPES else None
    return Entry("audit" if audit else "native",
                 uuid if isinstance(uuid, str) and uuid else None, records[0].get("ts"),
                 records, [str(r["locator"])[len(prefix):] for r in records])


class ClaudeDesktopAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="claude_desktop",
        display_name="Claude Desktop (local agent sessions)",
        surface="desktop",
        store_globs=("<config>/Claude/local-agent-mode-sessions",),
        supported_schema_versions=(SCHEMA,),
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = PATTERNS

    def __init__(self) -> None:
        self._cache = css.DocumentCache()

    # -- discovery -------------------------------------------------------------------
    def make_candidate(self, path: Path, kind: str | None = None) -> StoreCandidate:
        refused: list[tuple[str, str]] = []
        size = sum(s for local in _walk(path, self.member_filter(path), refused)
                   for _rel, _p, s in local.logs)
        size += len(refused)  # linked or unreadable logs are accounted at snapshot time
        return StoreCandidate(
            store_id=store_id_for(self.adapter_id, path), adapter_id=self.adapter_id,
            path=str(path), kind=kind or "dir",
            status=StoreStatus.READY if size else StoreStatus.EMPTY, size_bytes=size,
        )

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        sampled = 0
        for local in _walk(path, self.member_filter(path)):
            for _rel, log, size in local.logs:
                if not size:
                    continue
                keys = sample_jsonl_keys(log)
                if keys & _RECORD_KEYS:
                    return SCHEMA, True, ()
                if keys:
                    return None, False, (f"unrecognized record keys: {sorted(keys)[:12]}",)
                sampled += 1
                if sampled >= SAMPLE_LOGS:
                    return None, False, ("sampled session logs hold no JSON records",)
        if sampled:
            return None, False, ("sampled session logs hold no JSON records",)
        return SCHEMA, True, ()

    # -- snapshot --------------------------------------------------------------------
    def take_snapshot(self, spec: SnapshotSpec) -> Snapshot:
        root = Path(spec.source_path)
        member = self.member_filter(root)

        def admit(rel: str) -> bool:
            return _shape(rel) and (member is None or member(rel))

        def document(frozen: list[str] | tuple[str, ...]) -> dict[str, Any]:
            logs = {rel for rel in frozen if _kind(rel)}
            refused: list[tuple[str, str]] = []
            for _local in _walk(root, member, refused):
                pass  # accounting only: nothing is read here
            folders = sorted({"/".join(rel.split("/")[:3]) for rel in logs})
            return {"schema": DOC_SCHEMA,
                    "locals": {rel: _sibling(root, rel, member) for rel in folders},
                    "refused": [{"rel": rel, "reason": why}
                                for rel, why in sorted(set(refused)) if rel not in logs]}

        return css.freeze_composite(spec, patterns=PATTERNS, admit=admit, document=document)

    # -- manifest --------------------------------------------------------------------
    def _index(self, snapshot: Snapshot) -> _Index:
        def build() -> _Index:
            doc = css.load_document(self.frozen_path(snapshot, css.DERIVED_REL))
            folders: dict[str, _Folder] = {}
            stray: list[str] = []
            for rel, _path in self.files(snapshot):
                if css.is_derived(rel):
                    continue
                kind = _kind(rel)
                if kind is None:
                    stray.append(rel)
                    continue
                folder = folders.setdefault("/".join(rel.split("/")[:3]), _Folder())
                if kind == "audit":
                    folder.audit = rel
                else:
                    folder.nested.setdefault(rel.rsplit("/", 1)[1][:-6], []).append(rel)
            return _Index(doc, folders, tuple(stray))

        index: _Index = self._cache.get(snapshot, build)
        return index

    def _sessions(self, snapshot: Snapshot, folder: _Folder) -> tuple[str, ...]:
        """Session ids of a local folder: nested logs plus audit messages (cached).

        Audit messages without a usable session id (and damaged audit lines) join the
        folder's session only when it holds exactly one; otherwise they form the
        folder's ``~unbound`` chat, never another session's.
        """
        if folder.sessions is None:
            found = set(folder.nested)
            path = self.frozen_path(snapshot, folder.audit) if folder.audit else None
            for *_pos, obj in iter_jsonl(path) if path is not None else ():
                sid = _audit_line(obj)
                if isinstance(sid, str):
                    found.add(sid)
                elif sid is None:
                    folder.unbound = True
            if folder.unbound and len(found) != 1:
                found.add(UNBOUND)
            folder.sessions = tuple(sorted(found))
        return folder.sessions

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        index = self._index(snapshot)
        refs: list[NativeChatRef] = []
        for rel, folder in sorted(index.folders.items()):
            for sid in self._sessions(snapshot, folder):
                refs.append(self.ref(snapshot, f"{rel}/{sid}", f"{rel}?session={sid}"))
        unreadable = [f"{rel}: not a session log" for rel in index.stray]
        unreadable.extend(css.refusals(index.document))
        return refs, unreadable

    # -- records ---------------------------------------------------------------------
    def _entries(self, snapshot: Snapshot, rel: str, *, audit: bool,
                 keep: Callable[[Any], bool] | None = None) -> list[Entry]:
        path = self.frozen_path(snapshot, rel)
        if path is None:
            raise KeyError(rel)
        out: list[Entry] = []
        for line_no, start, end, raw, obj in iter_jsonl(path):
            if keep is not None and not keep(obj):
                continue
            entry = _decode(obj, rel, line_no, start, end, raw, audit=audit)
            if entry is not None:
                out.append(entry)
        return out

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        local_rel, _, sid = ref.native_id.rpartition("/")
        index = self._index(snapshot)
        folder = index.folders.get(local_rel)
        sessions = self._sessions(snapshot, folder) if folder is not None else ()
        if folder is None or sid not in sessions:
            raise KeyError(ref.native_id)
        sole = len([s for s in sessions if s != UNBOUND]) == 1

        def keep(obj: Any) -> bool:
            found = _audit_line(obj)
            if found is False:
                return False
            if found is None:  # see :meth:`_sessions`
                return sid == UNBOUND if UNBOUND in sessions else True
            return found == sid

        audit = (self._entries(snapshot, folder.audit, audit=True, keep=keep)
                 if folder.audit else [])
        native = [e for rel in folder.nested.get(sid, ())
                  for e in self._entries(snapshot, rel, audit=False)]
        entries = merge(audit, native)
        locals_ = index.document.get("locals")
        info = locals_.get(local_rel) if isinstance(locals_, dict) else None
        context = self._context(info if isinstance(info, dict) else {}, sid, sole)
        has_cwd = any(isinstance(r["meta"].get("cwd"), str) and r["meta"]["cwd"]
                      for e in entries for r in e.records)
        seq = 0
        for entry in entries:
            for rec in entry.records:
                for key, value in context.items():
                    if key == "cwd" and has_cwd:
                        continue
                    rec["meta"].setdefault(key, value)
                rec["seq"] = seq
                seq += 1
                yield rec

    @staticmethod
    def _context(info: dict[str, Any], sid: str, sole: bool) -> dict[str, Any]:
        """Sibling facts that apply to session ``sid`` (bound by ``cliSessionId``)."""
        cli = info.get("cli_session_id")
        if info.get("metadata") != "ok" or sid == UNBOUND or not (
                cli == sid or (cli is None and sole)):
            return {}
        out: dict[str, Any] = {}
        workspace = css.workspace_value(info.get("workspace"))
        if workspace:
            out["cwd"] = workspace
        created = css.time_value(info.get("created_at"))
        if created:
            out["session_created_at"] = created
        return out


__all__ = ["ClaudeDesktopAdapter"]
