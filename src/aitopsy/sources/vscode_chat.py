"""VS Code / Copilot Chat sessions (``workspaceStorage/*/chatSessions/*.json[l]``).

Also reads ``globalStorage/emptyWindowChatSessions/*.json[l]`` for chats opened
without a workspace. Two on-disk forms are understood: the classic whole-session
``.json`` document and the newer ``.jsonl`` mutation journal (``kind`` 0 = initial
state ``v``, 1 = set ``v`` at key path ``k``, 2 = push ``v`` onto the array at ``k``
(truncating at ``i`` first when given), 3 = delete ``k``), replayed in order. Only
chat session files are frozen; the large ``state.vscdb`` databases next to them
(and their ``-wal``/``-shm``/backup siblings) are never copied or opened.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.discovery.roots import expand_matrix
from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import (
    DiscoveryRoots,
    NativeChatRef,
    Snapshot,
    SnapshotSpec,
    SourceDescriptor,
    StoreCandidate,
)
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import canonical, iso_ts, iter_jsonl, json_pointer, load_json

WORKSPACE_PATTERNS: tuple[str, ...] = ("*/chatSessions/*.json", "*/chatSessions/*.jsonl")
EMPTY_WINDOW_PATTERNS: tuple[str, ...] = ("*.json", "*.jsonl")
SESSION_SUFFIXES = (".json", ".jsonl")
_PROBE_LIMIT = 5_000  # workspaces holding a chatSessions folder probed for a session file
_PROBE_ENTRIES = 50_000  # workspace folders examined in all (stat only) before admitting
_MAX_PATH_DEPTH = 32


def is_session_file(path: Path | str) -> bool:
    """Chat session documents only; never ``state.vscdb`` (or its sidecars/backups)."""
    name = Path(path).name.lower()
    return name.endswith(SESSION_SUFFIXES) and not name.startswith("state.vscdb")


def _container(state: Any, keys: list[Any], create: bool) -> Any:
    node = state
    for key in keys[:_MAX_PATH_DEPTH]:
        if isinstance(node, list) and isinstance(key, int) and -len(node) <= key < len(node):
            node = node[key]
        elif isinstance(node, dict) and isinstance(key, str | int):
            if str(key) not in node and create:
                node[str(key)] = {}
            node = node.get(str(key))
        else:
            return None
    return node


def _apply(state: Any, op: dict[str, Any]) -> Any:
    kind, keys, value = op.get("kind"), op.get("k"), op.get("v")
    if kind == 0:
        return value
    if not isinstance(keys, list) or not keys or not isinstance(state, dict | list):
        return state
    if kind == 2:
        target = _container(state, keys, create=False)
        if target is None:
            parent = _container(state, keys[:-1], create=True)
            if isinstance(parent, dict):
                parent[str(keys[-1])] = target = []
        if isinstance(target, list):
            index = op.get("i")
            if isinstance(index, int) and 0 <= index <= len(target):
                del target[index:]
            target.extend(value if isinstance(value, list) else [value])
        return state
    parent, last = _container(state, keys[:-1], create=kind == 1), keys[-1]
    if isinstance(parent, list) and isinstance(last, int) and -len(parent) <= last < len(parent):
        if kind == 1:
            parent[last] = value
        elif kind == 3:
            del parent[last]
    elif isinstance(parent, dict):
        if kind == 1:
            parent[str(last)] = value
        elif kind == 3:
            parent.pop(str(last), None)
    return state


def replay_journal(path: Path) -> Any:
    """Rebuild a session document from a ``.jsonl`` mutation journal."""
    state: Any = None
    for *_pos, obj in iter_jsonl(path):
        if not isinstance(obj, dict):
            continue
        if "kind" in obj:
            state = _apply(state, obj)
        elif isinstance(obj.get("requests"), list):
            state = obj  # a whole-document line (snapshot form): last one wins
    return state


def load_session(path: Path) -> Any:
    if path.name.lower().endswith(".jsonl"):
        return replay_journal(path)
    return load_json(path)


def _patterns_for(path: Path) -> tuple[str, ...]:
    return WORKSPACE_PATTERNS if path.name == "workspaceStorage" else EMPTY_WINDOW_PATTERNS


def _session_files(sessions: Path, admit: Callable[[Path], bool] | None) -> bool:
    try:
        return any(is_session_file(p) and (admit is None or admit(p))
                   for p in sessions.iterdir())
    except OSError:
        return False


def _has_sessions(workspace_storage: Path, admit: Callable[[Path], bool] | None = None) -> bool:
    """Bounded check for at least one ``*/chatSessions/*.json`` file.

    Workspaces in name order; refused workspaces (``admit``) are never listed, and a
    workspace without a ``chatSessions`` folder is skipped without counting, so the bound
    only applies to workspaces that could hold sessions. Past :data:`_PROBE_LIMIT` of
    those (or :data:`_PROBE_ENTRIES` workspaces in all), the store is admitted: its
    snapshot then checks every workspace, so no workspace is skipped silently.
    """
    try:
        entries = sorted(workspace_storage.iterdir())
    except OSError:
        return False
    probed = 0
    for examined, entry in enumerate(entries):
        if examined >= _PROBE_ENTRIES:
            return True
        sessions = entry / "chatSessions"
        try:
            if entry.is_symlink() or not sessions.is_dir():
                continue
        except OSError:
            continue
        if admit is not None and not (admit(entry) and admit(sessions)):
            continue
        if probed >= _PROBE_LIMIT:
            return True
        probed += 1
        if _session_files(sessions, admit):
            return True
    return False


def _nested_dicts(item: dict[str, Any]) -> tuple[dict[str, Any], ...]:
    return tuple(
        v
        for k in ("content", "value", "pastTenseMessage", "invocationMessage")
        if isinstance((v := item.get(k)), dict)
    )


def _item_is_private(item: dict[str, Any]) -> bool:
    return any(
        vis.private_block(d) or vis.declared_hidden(d) or vis.explicitly_hidden(d)
        for d in (item, *_nested_dicts(item))
    )


def _item_exp_hidden(item: dict[str, Any]) -> bool:
    return any(vis.explicitly_hidden(d) for d in (item, *_nested_dicts(item)))


def _item_privacy(item: dict[str, Any]) -> str | None:
    if _item_exp_hidden(item):
        return vis.HIDDEN
    return vis.strongest(*(vis.declared_privacy(d) for d in (item, *_nested_dicts(item))))


def _message_text(message: Any) -> str:
    if isinstance(message, str):
        return message
    if not isinstance(message, dict):
        return ""
    mcontent = message.get("content")
    if vis.explicitly_hidden(message) or (
        isinstance(mcontent, dict) and vis.explicitly_hidden(mcontent)
    ):
        return ""
    if isinstance(message.get("text"), str):
        return message["text"]
    if isinstance(mcontent, dict) and isinstance(mcontent.get("value"), str):
        if vis.private_block(mcontent) or vis.declared_hidden(mcontent):
            return ""
        return mcontent["value"]
    parts = message.get("parts")
    if isinstance(parts, list):
        return "".join(
            str(p.get("text", ""))
            for p in parts
            if isinstance(p, dict) and not _item_is_private(p)
        )
    return ""


def _item_chunk(item: dict[str, Any]) -> str:
    if vis.is_redacted(item) or any(vis.is_redacted(d) for d in _nested_dicts(item)):
        return ""
    value = item.get("value")
    content = item.get("content")
    if isinstance(value, str):
        return value
    if isinstance(content, dict) and isinstance(content.get("value"), str):
        return content["value"]
    if isinstance(content, str):
        return content
    invocation = item.get("pastTenseMessage") or item.get("invocationMessage")
    if isinstance(invocation, dict):
        invocation = invocation.get("value")
    return invocation if isinstance(invocation, str) else ""


def _response_text(response: Any) -> str:
    if isinstance(response, str):
        return response
    if isinstance(response, dict):
        response = [response]
    if not isinstance(response, list):
        return ""
    chunks: list[str] = []
    for item in response:
        if isinstance(item, str):
            chunks.append(item)
            continue
        if not isinstance(item, dict):
            continue
        if _item_is_private(item):
            continue
        chunk = _item_chunk(item)
        if chunk:
            chunks.append(chunk)
    return "".join(chunks)


class VSCodeChatAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="vscode_chat",
        display_name="VS Code Chat (Copilot)",
        surface="ide",
        store_globs=(
            "Code/User/workspaceStorage/*/chatSessions/*.json",
            "Code/User/globalStorage/emptyWindowChatSessions/*.json",
        ),
        supported_schema_versions=("session-json-v1",),
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = WORKSPACE_PATTERNS

    def candidate_paths(self, roots: DiscoveryRoots) -> Iterable[Path]:
        for path in self.admitted(expand_matrix(self.adapter_id, roots)):
            if not path.is_dir():
                continue
            if path.name == "workspaceStorage" and not _has_sessions(path, self.allows):
                continue
            yield path

    def discover(self, roots: DiscoveryRoots) -> Iterator[StoreCandidate]:
        self.ensure_bound(roots)  # never replaces the scan's configured filter
        for path in self.candidate_paths(roots):
            kind = "workspace_dir" if path.name == "workspaceStorage" else "dir"
            yield self.make_candidate(path, kind=kind)

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        if path.name == "workspaceStorage":
            ok = _has_sessions(path, self.allows)
        else:
            ok = path.is_dir() and _session_files(path, self.allows)
        return ("session-json-v1", True, ()) if ok else (None, False, ("no chat sessions",))

    def take_snapshot(self, spec: SnapshotSpec) -> Snapshot:
        return self.freeze(spec, _patterns_for(Path(spec.source_path)))

    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        seen: set[str] = set()
        files = self.files(snapshot)
        journals = {rel[: -len(".jsonl")] for rel, _p in files if rel.endswith(".jsonl")}
        for rel, path in files:
            if not is_session_file(rel):
                continue
            if rel.endswith(".json") and rel[: -len(".json")] in journals:
                continue  # migrated session: the journal is the newer, complete copy
            try:
                data = load_session(path)
            except (OSError, ValueError) as exc:
                unreadable.append(f"{rel}: {exc}")
                continue
            if not isinstance(data, dict) or not isinstance(data.get("requests"), list):
                unreadable.append(f"{rel}: not a chat session (no requests list)")
                continue
            native = str(data.get("sessionId") or Path(rel).stem)
            if native in seen:
                native = rel
            seen.add(native)
            project = rel.split("/", 1)[0] if rel.count("/") >= 2 else None
            refs.append(self.ref(snapshot, native, rel, data.get("customTitle"), project))
        return refs, unreadable

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        path = self.frozen_path(snapshot, ref.locator)
        if path is None or not is_session_file(ref.locator):
            return
        data = load_session(path)
        if not isinstance(data, dict):
            return
        seq = 0
        for idx, req in enumerate(data.get("requests") or []):
            if not isinstance(req, dict):
                continue
            ts = iso_ts(req.get("timestamp"))
            meta = {"request_id": req.get("requestId"), "model": req.get("modelId"),
                    "harness": "vscode_chat",
                    "format": "jsonl" if ref.locator.endswith(".jsonl") else "json"}
            req_exp_hid = vis.explicitly_hidden(req)
            req_priv = vis.HIDDEN if req_exp_hid else vis.declared_privacy(req, type_keys=())
            message = req.get("message")
            msg_content = message.get("content") if isinstance(message, dict) else None
            msg_exp_hid = (
                req_exp_hid
                or (isinstance(message, dict) and vis.explicitly_hidden(message))
                or (isinstance(msg_content, dict) and vis.explicitly_hidden(msg_content))
            )
            msg_priv = (
                vis.HIDDEN
                if msg_exp_hid
                else vis.strongest(
                    req_priv,
                    vis.declared_privacy(message, type_keys=())
                    if isinstance(message, dict)
                    else None,
                    vis.declared_privacy(msg_content) if isinstance(msg_content, dict) else None,
                )
            )
            u_author, u_kind, u_meta = AuthorKind.HUMAN_TYPED, MessageKind.TEXT, dict(meta)
            if msg_priv is not None:
                u_author, u_kind, hid = vis.privatize(u_author, msg_priv)
                u_meta.update(hid)
                u_meta["genuine_thinking"] = False
            yield make_record(
                seq=seq, locator=f"{ref.locator}#{json_pointer('requests', idx, 'message')}",
                role="user", author=u_author, text=_message_text(message), ts=ts,
                raw=canonical(message), kind=u_kind, meta=u_meta,
            )
            seq += 1
            response = req.get("response")
            if response in (None, [], ""):
                continue
            resp_items = (
                [response]
                if isinstance(response, dict)
                else (response if isinstance(response, list) else [])
            )
            for ridx, ritem in enumerate(resp_items):
                if not isinstance(ritem, dict) or not _item_is_private(ritem):
                    continue
                rchunk = _item_chunk(ritem)
                if not rchunk.strip():
                    continue
                item_exp = req_exp_hid or _item_exp_hidden(ritem)
                ipriv = vis.HIDDEN if item_exp else _item_privacy(ritem)
                is_gen = ipriv == vis.REASONING and not item_exp and req_priv != vis.HIDDEN
                t_auth = AuthorKind.ASSISTANT if is_gen else AuthorKind.SYSTEM
                t_kind = MessageKind.THINKING if is_gen else MessageKind.META
                t_meta = {
                    **meta,
                    "thinking": is_gen,
                    "genuine_thinking": is_gen,
                    **({} if is_gen else {"hidden": True}),
                }
                yield make_record(
                    seq=seq,
                    locator=f"{ref.locator}#{json_pointer('requests', idx, 'response', ridx)}",
                    role="assistant",
                    author=t_auth,
                    text=rchunk,
                    ts=ts,
                    raw=canonical(ritem),
                    kind=t_kind,
                    meta=t_meta,
                )
                seq += 1
            r_text = _response_text(response)
            if not r_text and resp_items and not req_priv:
                continue
            a_author, a_kind, a_meta = AuthorKind.ASSISTANT, MessageKind.TEXT, dict(meta)
            if req_priv is not None:
                a_author, a_kind, hid = vis.privatize(a_author, req_priv)
                a_meta.update(hid)
                a_meta["genuine_thinking"] = req_priv == vis.REASONING and not req_exp_hid
            yield make_record(
                seq=seq, locator=f"{ref.locator}#{json_pointer('requests', idx, 'response')}",
                role="assistant", author=a_author, text=r_text,
                ts=ts, raw=canonical(response), kind=a_kind, meta=a_meta,
            )
            seq += 1


__all__ = ["VSCodeChatAdapter"]
