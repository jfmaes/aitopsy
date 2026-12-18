"""Gemini CLI stores under ``~/.gemini`` (``tmp/<project>/...`` and ``history/``).

``tmp/<projectHash>/`` holds ``chats/session-*.json`` (``messages`` with ``type``
``user`` / ``gemini`` / ``info`` / ``error`` and optional ``toolCalls``), a
``logs.json`` prompt log grouped by ``sessionId``, and ``checkpoint*.json`` files
(``[{role, parts}]``). ``history/`` holds plain-text prompt history files.
Antigravity data under ``.gemini/antigravity`` is not scanned here.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any, ClassVar

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.domain.source import (
    DiscoveryRoots,
    NativeChatRef,
    Snapshot,
    SnapshotSpec,
    SourceDescriptor,
    StoreCandidate,
)
from aitopsy.snapshot._common import read_manifest
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import BaseAdapter, make_record
from aitopsy.sources._util import (
    canonical,
    first_str,
    flatten_content,
    holds_private_payload,
    iso_ts,
    json_pointer,
    load_json,
    visible_tool_output,
)

TMP_PATTERNS: tuple[str, ...] = ("*/chats/*.json", "*/logs.json", "*/checkpoint*.json")
HISTORY_PATTERNS: tuple[str, ...] = ("*",)
_TYPE_AUTHOR = {
    "user": AuthorKind.HUMAN_TYPED,
    "gemini": AuthorKind.ASSISTANT,
    "model": AuthorKind.ASSISTANT,
    "info": AuthorKind.SYSTEM,
    "error": AuthorKind.SYSTEM,
}


def _file_kind(rel: str) -> str:
    parts = rel.split("/")
    name = parts[-1]
    if len(parts) >= 2 and parts[-2] == "chats":
        return "chat"
    if name == "logs.json":
        return "log"
    if name.startswith("checkpoint"):
        return "checkpoint"
    return "other"


def _dumps(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value, sort_keys=True, default=str)


class GeminiCliAdapter(BaseAdapter):
    descriptor: ClassVar[SourceDescriptor] = SourceDescriptor(
        adapter_id="gemini_cli",
        display_name="Gemini CLI",
        surface="cli",
        store_globs=("~/.gemini/tmp/*/chats/*.json", "~/.gemini/history"),
        supported_schema_versions=("chats-v1", "history-v1"),
    )
    freeze_patterns: ClassVar[tuple[str, ...]] = TMP_PATTERNS

    @staticmethod
    def _is_history_path(path: Path) -> bool:
        return path.name == "history"

    def discover(self, roots: DiscoveryRoots) -> Iterator[StoreCandidate]:
        self.ensure_bound(roots)  # never replaces the scan's configured filter
        for path in self.admitted(self.candidate_paths(roots)):
            if path.is_dir():
                kind = "history_dir" if self._is_history_path(path) else "dir"
                yield self.make_candidate(path, kind=kind)

    def file_schema(self, path: Path) -> tuple[str | None, bool, tuple[str, ...]]:
        if self._is_history_path(path):  # admitted members only, like the snapshot
            ok = next(self._matching_files(path, 1, HISTORY_PATTERNS), None) is not None
            return ("history-v1", True, ()) if ok else (None, False, ("empty history",))
        return super().file_schema(path)

    def take_snapshot(self, spec: SnapshotSpec) -> Snapshot:
        patterns = HISTORY_PATTERNS if self._is_history_path(Path(spec.source_path)) else (
            TMP_PATTERNS
        )
        return self.freeze(spec, patterns)

    @staticmethod
    def _is_history(snapshot: Snapshot) -> bool:
        try:
            return read_manifest(snapshot.path).get("source_name") == "history"
        except (OSError, ValueError):
            return False

    # -- manifest ----------------------------------------------------------------------
    def list_chats(self, snapshot: Snapshot) -> tuple[list[NativeChatRef], list[str]]:
        refs: list[NativeChatRef] = []
        unreadable: list[str] = []
        if self._is_history(snapshot):
            for rel, _path in self.files(snapshot):
                refs.append(self.ref(snapshot, f"history:{rel}", rel))
            return refs, unreadable
        seen: set[str] = set()
        for rel, path in self.files(snapshot):
            kind = _file_kind(rel)
            project = rel.split("/", 1)[0] if "/" in rel else None
            try:
                data = load_json(path)
            except (OSError, ValueError) as exc:
                unreadable.append(f"{rel}: {exc}")
                continue
            if kind == "chat" and isinstance(data, dict):
                native = f"chat:{data.get('sessionId') or Path(rel).stem}"
                if native in seen:
                    native = f"chat:{rel}"
                seen.add(native)
                refs.append(self.ref(snapshot, native, rel, None, project))
            elif kind == "log" and isinstance(data, list):
                sessions = dict.fromkeys(
                    str(e.get("sessionId") or "unknown") for e in data if isinstance(e, dict)
                )
                for sid in sessions:
                    native = f"log:{project}:{sid}"
                    refs.append(self.ref(snapshot, native, f"{rel}?session={sid}", None, project))
            elif kind == "checkpoint" and isinstance(data, list):
                refs.append(self.ref(snapshot, f"checkpoint:{rel}", rel, None, project))
            else:
                unreadable.append(f"{rel}: unrecognized Gemini CLI file shape")
        return refs, unreadable

    # -- readers -----------------------------------------------------------------------
    def _read_session(self, rel: str, data: dict[str, Any]) -> Iterator[dict[str, Any]]:
        seq = 0
        for idx, msg in enumerate(data.get("messages") or []):
            if not isinstance(msg, dict):
                continue
            mtype = str(msg.get("type") or "")
            ts = iso_ts(msg.get("timestamp"))
            text, _types = flatten_content(msg.get("content"))
            pointer = json_pointer("messages", idx)
            author = _TYPE_AUTHOR.get(mtype, AuthorKind.SYSTEM)
            kind = MessageKind.ERROR if mtype == "error" else MessageKind.TEXT
            meta: dict[str, Any] = {"message_id": msg.get("id")}
            mdl = first_str(msg, "model", "modelId", "model_id")
            if mdl:
                meta["model"] = mdl.strip()[:120]
            cdict = msg.get("content") if isinstance(msg.get("content"), dict) else None
            msg_exp_hid = vis.explicitly_hidden(msg) or (
                cdict is not None and vis.explicitly_hidden(cdict)
            )
            mpriv = (
                vis.HIDDEN
                if msg_exp_hid
                else vis.strongest(
                    vis.declared_privacy(msg, type_keys=()),
                    vis.declared_privacy(cdict) if cdict is not None else None,
                )
            )
            if mpriv is not None:
                text, _ = flatten_content(msg.get("content"), include_private=True)
                author, kind, hid = vis.privatize(author, mpriv)
                meta.update(hid)
                meta["genuine_thinking"] = mpriv == vis.REASONING and not msg_exp_hid
            yield make_record(seq=seq, locator=f"{rel}#{pointer}", role=mtype, author=author,
                              text=text, ts=ts, raw=canonical(msg), kind=kind,
                              meta=meta)
            seq += 1
            for tidx, call in enumerate(msg.get("toolCalls") or []):
                if not isinstance(call, dict):
                    continue
                cptr = f"{rel}#{json_pointer('messages', idx, 'toolCalls', tidx)}"
                call_hidden = (
                    mpriv is not None
                    or msg_exp_hid
                    or vis.declared_hidden(call, type_keys=())
                    or vis.explicitly_hidden(call)
                )
                if call_hidden:
                    yield make_record(
                        seq=seq,
                        locator=cptr,
                        role="system",
                        author=AuthorKind.SYSTEM,
                        text="",
                        ts=iso_ts(call.get("timestamp")) or ts,
                        raw=canonical(call),
                        kind=MessageKind.META,
                        meta={"hidden": True},
                    )
                    seq += 1
                    continue
                text = f"{call.get('name', 'tool')}({_dumps(call.get('args', {}))})"
                yield make_record(seq=seq, locator=cptr, role="tool", author=AuthorKind.TOOL_CALL,
                                  text=text, ts=iso_ts(call.get("timestamp")) or ts,
                                  raw=canonical(call), kind=MessageKind.TOOL_IO,
                                  meta={"tool": call.get("name"), "status": call.get("status")})
                seq += 1
                if call.get("result") is not None:
                    res = call["result"]
                    res_hid = isinstance(res, dict) and (
                        vis.declared_hidden(res, type_keys=()) or vis.explicitly_hidden(res)
                    )
                    out_txt = "" if res_hid else visible_tool_output(res)
                    if not out_txt and holds_private_payload(res):
                        res_hid = True
                    if res_hid:
                        yield make_record(
                            seq=seq,
                            locator=f"{cptr}/result",
                            role="system",
                            author=AuthorKind.SYSTEM,
                            text="",
                            ts=ts,
                            raw=canonical(res),
                            kind=MessageKind.META,
                            meta={"hidden": True},
                        )
                    else:
                        yield make_record(
                            seq=seq,
                            locator=f"{cptr}/result",
                            role="tool",
                            author=AuthorKind.TOOL_RESULT,
                            text=out_txt,
                            ts=ts,
                            kind=MessageKind.TOOL_IO,
                            meta={"tool": call.get("name")},
                        )
                    seq += 1

    def _read_log(self, rel: str, data: list[Any], sid: str) -> Iterator[dict[str, Any]]:
        seq = 0
        for idx, entry in enumerate(data):
            if not isinstance(entry, dict) or str(entry.get("sessionId") or "unknown") != sid:
                continue
            etype = str(entry.get("type") or "user")
            base_author = _TYPE_AUTHOR.get(etype, AuthorKind.SYSTEM)
            author = base_author
            kind = MessageKind.ERROR if etype == "error" else MessageKind.TEXT
            meta: dict[str, Any] = {"message_id": entry.get("messageId")}
            exp_hid = vis.explicitly_hidden(entry)
            epriv = vis.HIDDEN if exp_hid else vis.declared_privacy(entry, type_keys=())
            if epriv is not None:
                author, kind, hid = vis.privatize(author, epriv)
                meta.update(hid)
                meta["genuine_thinking"] = (
                    epriv == vis.REASONING and not exp_hid and base_author is AuthorKind.ASSISTANT
                )
            yield make_record(seq=seq, locator=f"{rel}#{json_pointer(idx)}", role=etype,
                              author=author,
                              text=str(entry.get("message") or ""),
                              ts=iso_ts(entry.get("timestamp")), raw=canonical(entry),
                              kind=kind, meta=meta)
            seq += 1

    def _read_checkpoint(self, rel: str, data: list[Any]) -> Iterator[dict[str, Any]]:
        seq = 0
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                continue
            role = str(item.get("role") or "")
            parts = item.get("parts") if isinstance(item.get("parts"), list) else []
            base_author = _TYPE_AUTHOR.get(role, AuthorKind.SYSTEM)
            item_exp_hid = vis.explicitly_hidden(item)
            item_priv = vis.HIDDEN if item_exp_hid else vis.declared_privacy(item, type_keys=())
            mdl = first_str(item, "model", "modelId", "model_id")
            base_meta: dict[str, Any] = {"model": mdl.strip()[:120]} if mdl else {}
            author = base_author
            kind = MessageKind.TEXT
            texts: list[str] = []
            thought_parts: list[tuple[int, str, bool]] = []
            skipped_hidden = False
            for pidx, part in enumerate(parts):
                if not isinstance(part, dict):
                    continue
                part_exp_hid = item_exp_hid or vis.explicitly_hidden(part)
                ppriv = (
                    vis.HIDDEN
                    if part_exp_hid
                    else vis.strongest(item_priv, vis.declared_privacy(part))
                )
                if ppriv is not None:
                    ptext = part.get("text") if isinstance(part.get("text"), str) else ""
                    if ptext.strip():
                        is_gen = (
                            ppriv == vis.REASONING
                            and not part_exp_hid
                            and base_author is AuthorKind.ASSISTANT
                        )
                        thought_parts.append((pidx, ptext, is_gen))
                    else:
                        skipped_hidden = True
                    continue
                if "functionCall" in part:
                    call = part["functionCall"] or {}
                    if isinstance(call, dict) and (
                        vis.declared_hidden(call) or vis.explicitly_hidden(call)
                    ):
                        skipped_hidden = True
                        continue
                    author, kind = AuthorKind.TOOL_CALL, MessageKind.TOOL_IO
                    texts.append(f"{call.get('name', 'tool')}({_dumps(call.get('args', {}))})")
                elif "functionResponse" in part:
                    fresp = part["functionResponse"]
                    resp_inner = fresp.get("response") if isinstance(fresp, dict) else None
                    if (
                        isinstance(fresp, dict)
                        and (vis.declared_hidden(fresp) or vis.explicitly_hidden(fresp))
                    ) or (
                        isinstance(resp_inner, dict)
                        and (vis.declared_hidden(resp_inner) or vis.explicitly_hidden(resp_inner))
                    ):
                        skipped_hidden = True
                        continue
                    out_txt = visible_tool_output(fresp)
                    if not out_txt and (vis.holds_private(fresp) or holds_private_payload(fresp)):
                        skipped_hidden = True
                        continue
                    author, kind = AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO
                    texts.append(out_txt)
                elif isinstance(part.get("text"), str):
                    texts.append(part["text"])
            for pidx, ttext, is_gen in thought_parts:
                t_auth = AuthorKind.ASSISTANT if is_gen else AuthorKind.SYSTEM
                t_kind = MessageKind.THINKING if is_gen else MessageKind.META
                t_meta = {
                    **base_meta,
                    "thinking": is_gen,
                    "genuine_thinking": is_gen,
                    **({} if is_gen else {"hidden": True}),
                }
                yield make_record(
                    seq=seq,
                    locator=f"{rel}#{json_pointer(idx, 'parts', pidx)}",
                    role=role,
                    author=t_auth,
                    text=ttext,
                    raw=canonical(parts[pidx]),
                    kind=t_kind,
                    meta=t_meta,
                )
                seq += 1
            if texts or not thought_parts:
                row_meta = dict(base_meta)
                if (item_priv is not None or skipped_hidden) and not texts:
                    author, kind = AuthorKind.SYSTEM, MessageKind.META
                    row_meta.update(hidden=True, genuine_thinking=False)
                yield make_record(
                    seq=seq,
                    locator=f"{rel}#{json_pointer(idx)}",
                    role=role,
                    author=author,
                    text="\n".join(texts),
                    raw=canonical(item),
                    kind=kind,
                    meta=row_meta,
                )
                seq += 1

    def _read_history(self, rel: str, path: Path) -> Iterator[dict[str, Any]]:
        offset = 0
        seq = 0
        with path.open("rb") as handle:
            for line_no, raw in enumerate(handle, start=1):
                start, offset = offset, offset + len(raw)
                text = raw.decode("utf-8", errors="replace").strip()
                if not text:
                    continue
                yield make_record(seq=seq, locator=f"{rel}#L{line_no}", role="user",
                                  author=AuthorKind.HUMAN_TYPED, text=text, raw=raw.rstrip(b"\n"),
                                  byte_start=start, byte_end=offset)
                seq += 1

    def read_chat(self, snapshot: Snapshot, ref: NativeChatRef) -> Iterator[dict[str, Any]]:
        rel, _, query = ref.locator.partition("?session=")
        path = self.frozen_path(snapshot, rel)
        if path is None:
            return
        if ref.native_id.startswith("history:"):
            yield from self._read_history(rel, path)
            return
        data = load_json(path)
        if ref.native_id.startswith("chat:") and isinstance(data, dict):
            yield from self._read_session(rel, data)
        elif ref.native_id.startswith("log:") and isinstance(data, list):
            yield from self._read_log(rel, data, query)
        elif ref.native_id.startswith("checkpoint:") and isinstance(data, list):
            yield from self._read_checkpoint(rel, data)


__all__ = ["GeminiCliAdapter"]
