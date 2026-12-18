"""Grok Build CLI sessions: ``~/.grok/sessions/<group>/<session>/chat_history.jsonl``.

One session folder is one chat; its native id is ``<group>/<session>`` exactly as the
folders are named (case preserved), so the same session id in two groups stays two
chats. Only the shape ``<group>/<session>/chat_history.jsonl`` is admitted: telemetry
(``events.jsonl``), other logs and anything below a link are never opened, and the
configured exclusions and restricted-workspace terms apply before a folder is listed.

Each line of ``chat_history.jsonl`` declares a ``type``:

* ``system`` -- harness prompt: a non-quotable ``system``/``META`` record;
* ``user`` -- ``content`` string or ``[{"type": "text", "text": ...}]`` list: visible text
  only (private or unknown blocks never join it); typed human input stays unverified so
  authorship rules still apply;
* ``reasoning`` -- ``summary``: private ``THINKING``, never quotable;
* ``assistant`` -- ``content`` (string or blocks) plus an optional ``tool_calls`` array
  (``name``/``id``/``arguments``): the text is one record and every call its own
  ``tool_call`` record (``#L<n>/tool_calls/<i>``) whose arguments never read as prose;
* ``tool_result`` -- ``content`` string tied to ``tool_call_id``; status is typed only
  (an int ``exit_code`` or a boolean ``is_error``), never inferred from text.

A line or message that declares itself hidden (a true hidden/thought flag, a private
channel or visibility) is one private record. A line without ``type`` is read from its
structure only (``role``, ``tool_call_id``, ``tool_calls``, ``summary``); a ``user``
role read that way is a guess and stays at most ``human_pasted``. Any other line is
accounted as unreadable (``unparseable`` with ``unknown_type``), never as an empty
success. Messages keep their own timestamp only when they carry one.

Companions are read once, at snapshot time, and only these values are kept in the
snapshot's metadata document (:mod:`aitopsy.sources._session_snapshot`):
``prompt_context.json`` (an object with ``version`` and ``working_directory``) gives
the workspace; ``summary.json`` gives ``created_at``/``updated_at`` (session metadata,
never message times), ``parent_session_id`` and whether an ``agent_id`` is present.
Prompts, summaries and every other key are dropped. A delegated sub-session (a parent
id) is a peer agent's conversation: its user-role lines are ``peer_agent`` and can never
establish the user's instructions or biography. A session that names an agent but no
parent is uncertain: its user lines reach review as at most ``human_pasted``. A missing
or unusable companion only removes its metadata, never the chat. Folder names are never
a project identity: the workspace path is the only project hint.
"""

from __future__ import annotations

import json
import os
import stat
from collections.abc import Callable, Iterator
from dataclasses import dataclass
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
from aitopsy.sources import _blocks as blk
from aitopsy.sources import _session_snapshot as css
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import (
    canonical,
    first_str,
    flatten_content,
    holds_private_payload,
    iter_jsonl,
    peer_thread,
    reasoning_content,
    sample_jsonl_keys,
    store_id_for,
    tool_meta,
    visible_tool_output,
)

LOG_NAME = "chat_history.jsonl"
CONTEXT_NAME = "prompt_context.json"
SUMMARY_NAME = "summary.json"
SCHEMA = "grok-chat-history-v1"
DOC_SCHEMA = "grok_build.session-metadata.v1"
PATTERNS = (f"*/*/{LOG_NAME}",)
MAX_MEMBERS = 200_000
SAMPLE_LOGS = 8
_TYPES = frozenset(
    {"system", "user", "assistant", "reasoning", "tool_result", "backend_tool_call"}
)
_ROLE_TYPES = {"system": "system", "user": "user", "assistant": "assistant",
               "tool": "tool_result"}
_RECORD_KEYS = frozenset({"type", "role", "content", "tool_calls", "tool_call_id", "summary"})
_TS_KEYS = ("timestamp", "created_at", "ts")
_MAX_ARGUMENT_CHARS = 64 * 1024
_MAX_NAME_CHARS = 128

Part = tuple[str, str | None, AuthorKind, MessageKind, str, dict[str, Any], Any]


def _shape(rel: str) -> bool:
    """``<group>``, ``<group>/<session>`` or ``<group>/<session>/chat_history.jsonl``."""
    parts = rel.split("/")
    if len(parts) > 3 or any(p in ("", ".", "..") for p in parts):
        return False
    return parts[-1] == LOG_NAME if len(parts) == 3 else parts[-1] != LOG_NAME


@dataclass(frozen=True, slots=True)
class _Session:
    rel: str  # "<group>/<session>"
    log: Path
    size: int


def _walk(root: Path, member: Callable[[str], bool] | None,
          refused: list[tuple[str, str]] | None = None) -> Iterator[_Session]:
    """Admitted session logs below ``root`` in sorted order (lstat only, no reads).

    Links are never followed: a linked group, session or log is recorded in ``refused``
    with its reason instead. The member filter applies before anything below a refused
    folder is listed.
    """
    def ok(rel: str) -> bool:
        return _shape(rel) and (member is None or member(rel))

    def refuse(rel: str, reason: str) -> None:
        if refused is not None:
            refused.append((rel, reason))

    examined = 0
    for group in css.sorted_entries(root):
        if not ok(group.name):
            continue
        if group.is_symlink():
            refuse(group.name, css.LINK)
            continue
        if not group.is_dir(follow_symlinks=False):
            continue
        for session in css.sorted_entries(group.path):
            examined += 1
            if examined > MAX_MEMBERS:
                report_bound(root, f"stopped after {MAX_MEMBERS} Grok Build session folders")
                return
            rel = f"{group.name}/{session.name}"
            if not ok(rel):
                continue
            if session.is_symlink():
                refuse(rel, css.LINK)
                continue
            if not session.is_dir(follow_symlinks=False) or not ok(f"{rel}/{LOG_NAME}"):
                continue
            log = Path(session.path) / LOG_NAME
            try:
                st = os.lstat(log)
            except FileNotFoundError:
                continue
            except OSError:
                refuse(f"{rel}/{LOG_NAME}", "unreadable")
                continue
            if stat.S_ISLNK(st.st_mode):
                refuse(f"{rel}/{LOG_NAME}", css.LINK)
            elif not stat.S_ISREG(st.st_mode):
                refuse(f"{rel}/{LOG_NAME}", "not_a_file")
            else:
                yield _Session(rel, log, st.st_size)


def _companion(root: Path, rel: str, member: Callable[[str], bool] | None
               ) -> tuple[dict[str, Any] | None, str]:
    if member is not None and not member(rel):
        return None, "excluded"
    return css.read_companion(root / rel)


def session_metadata(root: Path, rel: str, member: Callable[[str], bool] | None
                     ) -> dict[str, Any]:
    """Allow-listed facts of one session's companions (never prompts or summaries)."""
    out: dict[str, Any] = {}
    context, status = _companion(root, f"{rel}/{CONTEXT_NAME}", member)
    if context is not None:
        if "version" in context and "working_directory" in context:
            workspace = css.workspace_value(context["working_directory"])
            version = css.label_value(context["version"])
            if workspace:
                out["workspace"] = workspace
            else:
                status = "invalid_workspace"
            if version is not None:
                out["context_version"] = version
        else:
            status = "unrecognized"
    out["prompt_context"] = status
    summary, status = _companion(root, f"{rel}/{SUMMARY_NAME}", member)
    if summary is not None:
        # Downgrade signals are honoured from any object; times only from the known shape.
        parent = vis.bounded_id(summary.get("parent_session_id"))
        if parent:
            out["parent_session_id"] = parent
        if summary.get("agent_id") not in (None, "", False):
            out["agent"] = True
        if "created_at" in summary or "updated_at" in summary:
            for key in ("created_at", "updated_at"):
                value = css.time_value(summary.get(key))
                if value:
                    out[key] = value
        else:
            status = "unrecognized"
    out["summary"] = status
    return out


@dataclass(frozen=True, slots=True)
class _Index:
    document: dict[str, Any]
    natives: tuple[str, ...]
    by_session: dict[str, tuple[str, ...]]  # session folder name -> native ids


@dataclass(frozen=True, slots=True)
class _Context:
    meta: dict[str, Any]
    delegated: bool
    agent: bool


def _line_type(obj: dict[str, Any]) -> tuple[str, bool]:
    """``(type, guessed)``: the declared ``type``, else a structural reading of the line."""
    declared = obj.get("type")
    if declared is not None:
        return (declared if isinstance(declared, str) and declared in _TYPES else "unknown",
                False)
    role = obj.get("role")
    if isinstance(role, str) and role in _ROLE_TYPES:
        return _ROLE_TYPES[role], True
    if "tool_call_id" in obj:
        return "tool_result", True
    if isinstance(obj.get("tool_calls"), list):
        return "assistant", True
    if "summary" in obj and "content" not in obj:
        return "reasoning", True
    return "unknown", True


def _line_ts(obj: dict[str, Any]) -> str | None:
    for key in _TS_KEYS:
        value = css.time_value(obj.get(key))
        if value:
            return value
    return None


def _visible_text(content: Any) -> str:
    """Visible text only: strings and text blocks (private, media and unknown blocks never)."""
    if isinstance(content, str):
        return content
    texts: list[str] = []
    for item in content if isinstance(content, list) else ():
        if isinstance(item, str):
            texts.append(item)
        elif isinstance(item, dict) and blk.category(item) == "text":
            texts.append(str(item.get("text") or ""))
    return "\n".join(t for t in texts if t)


def _private_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list | dict):
        return flatten_content(content, include_private=True)[0]
    return ""


def _marker(reason: str, obj: Any) -> Part:
    return ("", None, AuthorKind.SYSTEM, MessageKind.META, "",
            {"unparseable": True, reason: True}, obj)


def _human(text: str, ctx: _Context, guessed: bool) -> tuple[AuthorKind, dict[str, Any]]:
    """Author of a user-role line: never verified human input, capped when uncertain."""
    peer = peer_thread(text)
    if peer:
        return AuthorKind.PEER_AGENT, {"peer_thread_id": peer}
    if ctx.delegated:
        return AuthorKind.PEER_AGENT, {}
    if guessed:
        return AuthorKind.HUMAN_PASTED, {"role_guess": True}
    if ctx.agent:
        return AuthorKind.HUMAN_PASTED, {"agent_session": True}
    return AuthorKind.HUMAN_TYPED, {"author_unverified": True}


def _user(obj: dict[str, Any], ctx: _Context, guessed: bool) -> list[Part]:
    content = obj.get("content")
    if not isinstance(content, str | list):
        return [] if content is None else [_marker("unknown_content", obj)]
    text = _visible_text(content)
    privacy = vis.declared_privacy(obj, type_keys=())
    if privacy is None and not text.strip() and _private_text(content).strip():
        privacy = vis.REASONING  # only private blocks: never typed input
    author, extra = _human(text, ctx, guessed)
    kind = MessageKind.TEXT
    if privacy is not None:
        author, kind, hidden = vis.privatize(author, privacy)
        text, extra = _private_text(content), hidden
    return [("", "user", author, kind, text, extra, obj)]


def _call(tc: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """``name(arguments)`` text and typed telemetry of one tool call (never prose)."""
    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
    name = (first_str(tc, "name") or first_str(fn, "name") or "tool")[:_MAX_NAME_CHARS]
    args = tc["arguments"] if "arguments" in tc else fn.get("arguments", tc.get("input", {}))
    body = args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
    parsed: Any = args
    if isinstance(args, str) and len(args) <= _MAX_ARGUMENT_CHARS:
        try:
            parsed = json.loads(args)
        except (ValueError, RecursionError):
            parsed = None
    parsed = parsed if isinstance(parsed, dict) else {}
    meta = tool_meta(tool=name, command=first_str(parsed, "command", "cmd"),
                     path=first_str(parsed, "file_path", "path"))
    ident = vis.bounded_id(tc.get("id"))
    if ident:
        meta["tool_call_id"] = ident
    return f"{name}({body})", meta


class _Calls:
    """Telemetry of calls by id; a reused or hidden id lends nothing to its results."""

    def __init__(self) -> None:
        self.seen: dict[str, dict[str, Any]] = {}
        self.reused: set[str] = set()

    def add(self, ident: str | None, meta: dict[str, Any], private: bool) -> None:
        if not ident:
            return
        if ident in self.seen or private:
            self.reused.add(ident)
        self.seen[ident] = {k: meta[k] for k in ("tool", "command", "path") if k in meta}

    def telemetry(self, ident: str | None) -> dict[str, Any]:
        if not ident or ident in self.reused:
            return {}
        return dict(self.seen.get(ident, {}))


def _assistant(obj: dict[str, Any], calls: _Calls) -> list[Part]:
    privacy = vis.declared_privacy(obj, type_keys=())
    content = obj.get("content")
    model = obj.get("model")
    base = {"model": model[:120]} if isinstance(model, str) and model.strip() else {}
    parts: list[Part] = []
    if privacy is not None:
        author, kind, hidden = vis.privatize(AuthorKind.ASSISTANT, privacy)
        parts.append(("", "assistant", author, kind, _private_text(content),
                      {**base, **hidden}, content))
    elif isinstance(content, str):
        if content.strip():
            parts.append(("", "assistant", AuthorKind.ASSISTANT, MessageKind.TEXT, content,
                          dict(base), content))
    elif isinstance(content, list):
        for i, author, kind, text, extra in blk.split_blocks(AuthorKind.ASSISTANT, content):
            parts.append((f"/content/{i}", "assistant", author, kind, text,
                          {**base, **extra}, content[i]))
    elif content is not None:
        parts.append(_marker("unknown_content", content))
    raw_calls = obj.get("tool_calls")
    for i, tc in enumerate(raw_calls if isinstance(raw_calls, list) else ()):
        if not isinstance(tc, dict):
            parts.append((f"/tool_calls/{i}", *_marker("unknown_call", tc)[1:]))
            continue
        text, meta = _call(tc)
        tc_exp = (
            vis.explicitly_hidden(obj)
            or vis.explicitly_hidden(tc)
            or vis.explicitly_hidden(tc.get("function"))
        )
        tc_priv = (
            vis.HIDDEN
            if tc_exp
            else vis.strongest(
                privacy,
                vis.declared_privacy(tc, type_keys=()),
                vis.declared_privacy(tc.get("function"), type_keys=()),
            )
        )
        calls.add(meta.get("tool_call_id"), meta, tc_priv is not None)
        author, kind = AuthorKind.TOOL_CALL, MessageKind.TOOL_IO
        if tc_priv is not None:
            author, kind, hidden = vis.privatize(author, tc_priv)
            meta.update(hidden)
        parts.append((f"/tool_calls/{i}", "assistant", author, kind, text, meta, tc))
    if len(parts) == 1 and parts[0][0].startswith("/content/"):
        parts[0] = ("", *parts[0][1:])  # one meaningful block keeps the line's locator
    return parts


def _tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return visible_tool_output(content)
    texts: list[str] = []
    for item in content if isinstance(content, list) else ():
        if isinstance(item, str):
            out = visible_tool_output(item)
            if out:
                texts.append(out)
        elif isinstance(item, dict) and blk.category(item) == "text":
            out = visible_tool_output(str(item.get("text") or ""))
            if out:
                texts.append(out)
    return "\n".join(texts)


def _tool_result(obj: dict[str, Any], calls: _Calls) -> list[Part]:
    content = obj.get("content")
    if content is not None and not isinstance(content, str | list):
        return [_marker("unknown_content", obj)]
    meta: dict[str, Any] = {}
    ident = vis.bounded_id(obj.get("tool_call_id"))
    if ident:
        meta["tool_call_id"] = ident
        meta.update(calls.telemetry(ident))
    code = vis.typed_code(obj.get("exit_code"))
    if code is not None:
        meta["exit_code"] = code
    flag = vis.typed_bool(obj.get("is_error"))
    if flag is not None:
        meta["is_error"] = flag
    author, kind, text = AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO, _tool_result_text(content)
    exp_hid = vis.explicitly_hidden(obj) or (not text and holds_private_payload(content))
    privacy = vis.HIDDEN if exp_hid else vis.declared_privacy(obj, type_keys=())
    if privacy is not None:
        author, kind, hidden = vis.privatize(author, privacy)
        text = "" if exp_hid else _private_text(content)
        meta.update(hidden)
    return [("", "tool", author, kind, text, meta, obj)]


def _parts(obj: dict[str, Any], ctx: _Context, calls: _Calls) -> list[Part]:
    ltype, guessed = _line_type(obj)
    if ltype == "system":
        hidden = {"hidden": True} if vis.declared_privacy(obj, type_keys=()) else {}
        return [("", "system", AuthorKind.SYSTEM, MessageKind.META,
                 _private_text(obj.get("content")), hidden, obj)]
    if ltype == "reasoning":
        body = obj["summary"] if obj.get("summary") is not None else obj.get("content")
        genuine = vis.declared_privacy(obj, type_keys=()) is None and not vis.explicitly_hidden(obj)
        rtext = reasoning_content(body) if genuine else _private_text(body)
        return [("", "assistant", AuthorKind.ASSISTANT, MessageKind.THINKING,
                 rtext,
                 {"thinking": True, "hidden": True, "genuine_thinking": genuine}, obj)]
    if ltype == "user":
        return _user(obj, ctx, guessed)
    if ltype == "assistant":
        parts = _assistant(obj, calls)
        return [(*p[:5], {**p[5], "role_guess": True}, p[6]) for p in parts] if guessed else (
            parts)
    if ltype == "tool_result":
        return _tool_result(obj, calls)
    if ltype == "backend_tool_call":
        kind_obj = obj.get("kind")
        if not isinstance(kind_obj, dict):
            return [_marker("unknown_call", obj)]
        name = (
            first_str(kind_obj, "name", "tool_type", "type") or "backend_tool"
        )[:_MAX_NAME_CHARS]
        args = kind_obj["input"] if "input" in kind_obj else kind_obj.get("action", {})
        body = args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
        bmeta = tool_meta(tool=name)
        ident = vis.bounded_id(kind_obj.get("call_id") or kind_obj.get("id"))
        if ident:
            bmeta["tool_call_id"] = ident
        st_val = kind_obj.get("status")
        if isinstance(st_val, str) and st_val.strip():
            bmeta["status"] = st_val.strip()[:32]
        b_exp = vis.explicitly_hidden(obj) or vis.explicitly_hidden(kind_obj)
        privacy = (
            vis.HIDDEN
            if b_exp
            else vis.strongest(
                vis.declared_privacy(obj, type_keys=()),
                vis.declared_privacy(kind_obj, type_keys=()),
            )
        )
        calls.add(ident, bmeta, privacy is not None)
        author, kind = AuthorKind.TOOL_CALL, MessageKind.TOOL_IO
        if privacy is not None:
            author, kind, hid = vis.privatize(author, privacy)
            bmeta.update(hid)
        return [("", "assistant", author, kind, f"{name}({body})", bmeta, obj)]
    return [_marker("unknown_type", obj)]


def decode_log(path: Path, rel: str, ctx: _Context) -> Iterator[dict[str, Any]]:
    """Ordered records of one ``chat_history.jsonl`` (``#L<n>`` line locators)."""
    seq = 0
    calls = _Calls()
    for line_no, start, end, raw, obj in iter_jsonl(path):
        locator = f"{rel}#L{line_no}"
        if not isinstance(obj, dict):
            yield make_record(seq=seq, locator=locator, role=None, author=AuthorKind.SYSTEM,
                              text="", raw=raw, kind=MessageKind.META, byte_start=start,
                              byte_end=end, meta={**ctx.meta, "unparseable": True})
            seq += 1
            continue
        ts = _line_ts(obj)
        parts = _parts(obj, ctx, calls)
        whole = len(parts) == 1 and not parts[0][0]
        for suffix, role, author, kind, text, extra, body in parts:
            yield make_record(
                seq=seq, locator=locator + suffix, role=role, author=author, text=text, ts=ts,
                raw=raw if whole else canonical(body), kind=kind, byte_start=start,
                byte_end=end, meta={**ctx.meta, **extra},
            )
            seq += 1


class GrokBuildAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="grok_build",
        display_name="Grok Build",
        surface="cli",
        store_globs=(f"~/.grok/sessions/*/*/{LOG_NAME}",),
        supported_schema_versions=(SCHEMA,),
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = PATTERNS

    def __init__(self) -> None:
        self._cache = css.DocumentCache()

    # -- discovery -------------------------------------------------------------------
    def make_candidate(self, path: Path, kind: str | None = None) -> StoreCandidate:
        refused: list[tuple[str, str]] = []
        size = sum(s.size for s in _walk(path, self.member_filter(path), refused))
        size += len(refused)  # linked or unreadable logs are accounted at snapshot time
        return StoreCandidate(
            store_id=store_id_for(self.adapter_id, path), adapter_id=self.adapter_id,
            path=str(path), kind=kind or "dir",
            status=StoreStatus.READY if size else StoreStatus.EMPTY, size_bytes=size,
        )

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        """Structural fingerprint from a few admitted logs (filters apply first)."""
        sampled = 0
        for session in _walk(path, self.member_filter(path)):
            if session.size == 0:
                continue
            keys = sample_jsonl_keys(session.log)
            if keys & _RECORD_KEYS:
                return SCHEMA, True, ()
            if keys:
                return None, False, (f"unrecognized record keys: {sorted(keys)[:12]}",)
            sampled += 1
            if sampled >= SAMPLE_LOGS:
                break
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
            logs = {rel for rel in frozen if rel.endswith("/" + LOG_NAME)}
            refused: list[tuple[str, str]] = []
            for _session in _walk(root, member, refused):
                pass  # accounting only: nothing is read here
            sessions = {rel.rsplit("/", 1)[0]: session_metadata(root, rel.rsplit("/", 1)[0],
                                                                member)
                        for rel in sorted(logs)}
            return {"schema": DOC_SCHEMA, "sessions": sessions, "refused": [
                {"rel": rel, "reason": why} for rel, why in sorted(set(refused))
                if rel not in logs]}

        return css.freeze_composite(spec, patterns=PATTERNS, admit=admit, document=document)

    # -- manifest --------------------------------------------------------------------
    def _index(self, snapshot: Snapshot) -> _Index:
        def build() -> _Index:
            doc = css.load_document(self.frozen_path(snapshot, css.DERIVED_REL))
            natives = tuple(
                rel.rsplit("/", 1)[0] for rel, _p in self.files(snapshot)
                if not css.is_derived(rel) and _is_log(rel)
            )
            by_session: dict[str, list[str]] = {}
            for native in natives:
                by_session.setdefault(native.split("/", 1)[1], []).append(native)
            return _Index(doc, natives, {k: tuple(v) for k, v in by_session.items()})

        index: _Index = self._cache.get(snapshot, build)
        return index

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        index = self._index(snapshot)
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        for rel, _path in self.files(snapshot):
            if css.is_derived(rel):
                continue
            if not _is_log(rel):
                unreadable.append(f"{rel}: not a session log")
                continue
            refs.append(self.ref(snapshot, rel.rsplit("/", 1)[0], rel))
        unreadable.extend(css.refusals(index.document))
        return refs, unreadable

    # -- records ---------------------------------------------------------------------
    def _context(self, index: _Index, native: str) -> _Context:
        sessions = index.document.get("sessions")
        info = sessions.get(native) if isinstance(sessions, dict) else None
        info = info if isinstance(info, dict) else {}
        meta: dict[str, Any] = {"harness": "grok_build", "schema": SCHEMA}
        workspace = css.workspace_value(info.get("workspace"))
        if workspace:
            meta["cwd"] = workspace
        for key in ("created_at", "updated_at"):
            value = css.time_value(info.get(key))
            if value:
                meta[f"session_{key}"] = value
        parent = vis.bounded_id(info.get("parent_session_id"))
        if parent:
            meta["parent_session_id"] = self._resolve_parent(index, native, parent)
            meta["is_sidechain"] = True
        agent = info.get("agent") is True and not parent
        if agent:
            meta["agent_session"] = True
        return _Context(meta, bool(parent), agent)

    @staticmethod
    def _resolve_parent(index: _Index, native: str, parent: str) -> str:
        """The parent's native id when the snapshot holds it unambiguously (same group
        first), else the recorded id unchanged (a link to nothing, never a guess)."""
        found = index.by_session.get(parent, ())
        group = native.split("/", 1)[0]
        same = [n for n in found if n.split("/", 1)[0] == group]
        if len(same) == 1:
            return same[0]
        return found[0] if len(found) == 1 else parent

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        path = self.frozen_path(snapshot, ref.locator)
        if path is None or not _is_log(ref.locator):
            raise KeyError(ref.locator)
        yield from decode_log(path, ref.locator, self._context(self._index(snapshot),
                                                               ref.native_id))


def _is_log(rel: str) -> bool:
    parts = rel.split("/")
    return len(parts) == 3 and parts[2] == LOG_NAME and _shape(rel)


__all__ = ["GrokBuildAdapter", "decode_log", "session_metadata"]
