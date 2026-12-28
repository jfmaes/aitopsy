"""Antigravity ACP ``transcript.jsonl`` / ``transcript_full.jsonl`` decoder.

Reads ``<conv_id>/.system_generated/logs/transcript.jsonl`` and lazily consults
``transcript_full.jsonl`` only when ``truncated_fields`` clipped prose/thinking, a user
prompt or a typed tool result / error event (``GENERIC`` log rows stay compact). A full
row replaces a compact one only on proven event identity (step and call ids or
timestamps, never the line number alone) when exactly one complete candidate in the
bounded window matches (see :mod:`aitopsy.sources.antigravity_join`); an oversized
full tool row is never decoded. Emits separate ``AuthorKind.ASSISTANT`` +
``MessageKind.THINKING`` records before prose/tool calls so Antigravity's thinking
streams are preserved first-class.

Every declared hidden label (``thought``/``reasoning``/``analysis`` flags or bodies,
thinking parts, compact/full rows that disagree on visibility) is private reasoning.
Unresolved clipped prose or tool output becomes ``META`` flagged ``truncated``: never a
quotable turn, a typed user statement or an implied success. Tool rows carry typed
status only: ``exit_code`` (``0`` kept), ``is_error``, ``tool_status`` and bounded ids.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.sources import _visibility as vis
from aitopsy.sources import antigravity_join as join
from aitopsy.sources._base import make_record
from aitopsy.sources._util import (
    first_str,
    iso_ts,
    local_workspace_path,
    tool_meta,
    usage_tokens,
    visible_tool_output,
)

_VISIBLE_FIELDS = frozenset({"content", "text", "parts", "message", "prompt", "*"})
_CALL_FIELDS = frozenset({"tool_calls", "toolcalls", "parts", "*"})
_TOOL_RESULT_TYPES = frozenset({"GENERIC", *join.HYDRATED_TOOL_TYPES})
_SYSTEM_TYPES = frozenset({"SYSTEM_MESSAGE", "CHECKPOINT"})
_RESULT_IDS = (
    ("tool_call_id", "tool_call_id"), ("toolCallId", "tool_call_id"), ("call_id", "call_id"),
    ("callId", "call_id"), ("tool_use_id", "tool_use_id"), ("toolUseId", "tool_use_id"),
)
_CALL_IDS = (("id", "tool_call_id"), *_RESULT_IDS)
_EXIT_KEYS = ("exit_code", "exitCode", "returncode", "return_code")
_FAILED = frozenset({"error", "errored", "failed", "failure"})
_STOPPED = frozenset({"cancelled", "canceled", "aborted", "interrupted", "killed",
                      "timeout", "timedout", "expired"})


def is_skipped_brain_rel(rel: str) -> bool:
    """True for noisy generated scratch/step files inside an Antigravity brain tree."""
    return not is_admitted_brain_member(rel)


def is_admitted_brain_member(rel: str) -> bool:
    """Fast directory/file pruner for Antigravity ``brain/`` trees.

    Prunes ``scratch/`` and everything under ``.system_generated/`` except
    ``.system_generated/logs/{transcript,transcript_full}.jsonl`` before descending.
    """
    clean = rel.strip("/")
    if not clean:
        return True
    parts = clean.split("/")
    if "scratch" in parts:
        return False
    if ".system_generated" in parts:
        idx = parts.index(".system_generated")
        rest = parts[idx + 1 :]
        if not rest:
            return True
        if rest[0] != "logs":
            return False
        if len(rest) == 1:
            return True
        return len(rest) == 2 and rest[1] in ("transcript.jsonl", "transcript_full.jsonl")
    return True


_CWD_KEYS = (
    "cwd", "working_directory", "workingDirectory", "workspace_path", "workspacePath",
    "workspace_root", "workspaceRoot", "workspace", "project_root", "projectRoot",
)


def _host_cwd(obj: dict[str, Any]) -> str | None:
    """Only complete, absolute transport paths may bind a workspace, never prompt text."""
    clipped = join.truncated_fields(obj)
    if "*" in clipped:
        return None
    for source in (obj, None if "metadata" in clipped else obj.get("metadata")):
        if not isinstance(source, dict):
            continue
        for key in _CWD_KEYS:
            if source is obj and key.lower() in clipped:
                continue
            if path := local_workspace_path(source.get(key)):
                return path
    return None


def _part_hidden(part: dict[str, Any]) -> bool:
    return vis.declared_hidden(part) or any(
        vis.label(k) in vis.THOUGHT_LABELS and v for k, v in part.items()
    )


def _extract_parts(
    obj: dict[str, Any],
) -> tuple[list[str], list[str], list[dict[str, Any]], set[str]]:
    cdict = obj.get("content") if isinstance(obj.get("content"), dict) else None
    row_priv = vis.strongest(
        vis.declared_privacy(obj, type_keys=("content_type", "contentType")),
        vis.declared_privacy(cdict) if cdict is not None else None,
    )
    row_is_hidden_flag = vis.explicitly_hidden(obj) or (
        cdict is not None and vis.explicitly_hidden(cdict)
    )
    row_hidden = row_priv is not None or row_is_hidden_flag
    thoughts, hb_ng = vis.hidden_bodies_split(obj)
    non_genuine: set[str] = set(thoughts) if row_is_hidden_flag else set(hb_ng)
    texts: list[str] = []
    calls: list[dict[str, Any]] = []
    for key in ("parts", "content"):
        parts = obj.get(key)
        if not isinstance(parts, list):
            continue
        for part in parts:
            if isinstance(part, str):
                if part.strip():
                    if row_hidden:
                        thoughts.append(part)
                        if row_is_hidden_flag:
                            non_genuine.add(part)
                    else:
                        texts.append(part)
                continue
            if not isinstance(part, dict):
                continue
            part_is_hidden_flag = row_is_hidden_flag or vis.explicitly_hidden(part)
            hidden = row_hidden or _part_hidden(part) or part_is_hidden_flag
            text = first_str(part, "text", "content")
            if text and text.strip():
                if hidden:
                    thoughts.append(text)
                    if part_is_hidden_flag or vis.declared_privacy(part) != vis.REASONING:
                        non_genuine.add(text)
                else:
                    texts.append(text)
            part_hb, part_hb_ng = vis.hidden_bodies_split(part)
            thoughts.extend(part_hb)
            if part_is_hidden_flag:
                non_genuine.update(part_hb)
            else:
                non_genuine.update(part_hb_ng)
            call = part.get("functionCall", part.get("function_call"))
            if (
                not hidden
                and isinstance(call, dict)
                and not vis.declared_hidden(call)
                and not vis.explicitly_hidden(call)
            ):
                calls.append(call)
    body = first_str(obj, "content", "text", "message", "prompt")
    if body and body.strip() and body not in texts:
        if row_hidden or vis.overlaps_hidden(body, thoughts):
            thoughts.append(body)  # a hidden row, or a backfill repeating private text
            if row_is_hidden_flag or row_priv != vis.REASONING:
                non_genuine.add(body)
        elif body != "\n".join(texts):
            texts.append(body)
    if not row_hidden:
        raw_calls = obj.get("tool_calls", obj.get("toolCalls"))
        for tc in raw_calls if isinstance(raw_calls, list) else []:
            if (
                isinstance(tc, dict)
                and not vis.declared_hidden(tc)
                and not vis.explicitly_hidden(tc)
            ):
                calls.append(tc)
    split_th, split_vis = _split_visible(thoughts, texts)
    if row_is_hidden_flag:
        non_genuine.update(split_th)
    return split_th, split_vis, calls, non_genuine


def _split_visible(thoughts: list[str], texts: list[str]) -> tuple[list[str], list[str]]:
    """Drop visible text that repeats private text; it joins the thoughts instead."""
    hidden = list(dict.fromkeys(thoughts))
    visible = [t for t in texts if not vis.overlaps_hidden(t, hidden)]
    hidden.extend(t for t in texts if t not in visible and t not in hidden)
    return hidden, visible


def _hides_more(compact: dict[str, Any], full: dict[str, Any]) -> bool:
    """The clipped row declares private something its complete row presents as visible."""
    if vis.declared_hidden(compact, type_keys=()) and not vis.declared_hidden(full, type_keys=()):
        return True
    mine = {vis.label(k) for k, v in compact.items()
            if vis.label(k) in vis.THOUGHT_LABELS and vis.hidden_bodies({k: v})}
    if not mine <= {vis.label(k) for k in full if vis.label(k) in vis.THOUGHT_LABELS}:
        return True
    for key in ("parts", "content"):
        clipped, whole = compact.get(key), full.get(key)
        if not isinstance(clipped, list):
            continue
        whole = whole if isinstance(whole, list) else []
        for i, part in enumerate(clipped):
            if isinstance(part, dict) and _part_hidden(part) and not (
                i < len(whole) and isinstance(whole[i], dict) and _part_hidden(whole[i])
            ):
                return True
    return False


def _call_record(
    tc: dict[str, Any], *, seq: int, locator: str, ts: str | None, meta: dict[str, Any]
) -> dict[str, Any]:
    name = str(tc.get("name") or tc.get("tool") or "tool")
    args = tc.get("args") if tc.get("args") is not None else tc.get("arguments", {})
    body = args if isinstance(args, str) else json.dumps(args, sort_keys=True, default=str)
    arg_map = args if isinstance(args, dict) else {}
    tmeta = tool_meta(
        tool=name,
        command=first_str(arg_map, "command", "CommandLine", "cmd"),
        path=first_str(arg_map, "path", "Path", "file_path", "TargetFile"),
    )
    for key, target in _CALL_IDS:
        ident = vis.bounded_id(tc.get(key))
        if ident and target not in tmeta:
            tmeta[target] = ident
    return make_record(
        seq=seq,
        locator=locator,
        role="assistant",
        author=AuthorKind.TOOL_CALL,
        text=f"{name}({body})",
        ts=ts,
        kind=MessageKind.TOOL_IO,
        meta={**meta, **tmeta},
    )


def _tool_text(obj: dict[str, Any]) -> str:
    for key in join.TOOL_FIELDS:
        val = obj.get(key)
        if val not in (None, "", [], {}):
            if isinstance(val, dict) and (
                vis.declared_hidden(val, type_keys=()) or vis.explicitly_hidden(val)
            ):
                return ""
            return visible_tool_output(val)
    if isinstance(obj.get("error"), dict):
        err = obj["error"]
        if vis.declared_hidden(err, type_keys=()) or vis.explicitly_hidden(err):
            return ""
        return first_str(err, "message", "text") or ""
    return ""


def _tool_status(obj: dict[str, Any], rtype: str) -> tuple[dict[str, Any], bool]:
    """Typed status of a tool row and whether it is a non-success (error/cancel/timeout)."""
    out: dict[str, Any] = {}
    nested = obj.get("metadata") if isinstance(obj.get("metadata"), dict) else {}
    code = next((c for src in (obj, nested) for k in _EXIT_KEYS
                 if (c := vis.typed_code(src.get(k))) is not None), None)
    if code is not None:
        out["exit_code"] = code
    flag = vis.typed_bool(obj["is_error"] if "is_error" in obj else obj.get("isError"))
    error = obj.get("error")
    declared = error is True or (isinstance(error, str | dict) and bool(error))
    status = vis.label(next((v for v in (obj.get("status"), obj.get("state"))
                             if isinstance(v, str)), ""))[:32]
    if rtype == "ERROR_MESSAGE" or (flag is None and (declared or status in _FAILED)):
        out["is_error"] = True
    elif flag is not None:
        out["is_error"] = flag
    if status:
        out["tool_status"] = status
    for key, target in _RESULT_IDS:
        ident = vis.bounded_id(obj.get(key))
        if ident and target not in out:
            out[target] = ident
    failed = out.get("is_error") is True or status in _FAILED | _STOPPED or code not in (None, 0)
    return out, failed


def _user_parts(
    obj: dict[str, Any], compact: dict[str, Any] | None, meta: dict[str, Any]
) -> tuple[str, AuthorKind, MessageKind]:
    _, texts, _, _ = _extract_parts(obj)
    # Multiple conflicting scalar representations are not a complete
    # typed turn, even if a clipped prefix looks self-contained.
    fields = {obj[k].strip() for k in ("content", "text", "message", "prompt")
              if isinstance(obj.get(k), str) and obj[k].strip()}
    hidden = any(vis.declared_hidden(o, type_keys=()) for o in (obj, compact) if o is not None)
    if hidden:
        meta.update(hidden=True, is_meta=True)
    elif join.truncated_fields(obj) & _VISIBLE_FIELDS:
        meta.update(truncated=True, is_meta=True)
    elif len(fields) > 1:
        meta.update(ambiguous=True, is_meta=True)
    else:
        meta["author_unverified"] = True
    kind = MessageKind.META if hidden or meta.get("truncated") else MessageKind.TEXT
    author = AuthorKind.HARNESS_INJECTED if meta.get("is_meta") else AuthorKind.HUMAN_TYPED
    return "\n".join(texts), author, kind


def _planner_parts(
    obj: dict[str, Any], compact: dict[str, Any] | None, meta: dict[str, Any]
) -> tuple[list[str], list[str], list[dict[str, Any]], dict[str, Any], set[str]]:
    thoughts, texts, calls, non_genuine = _extract_parts(obj)
    if compact is not None:
        if _hides_more(compact, obj):
            non_genuine.update(thoughts)
            non_genuine.update(texts)
            thoughts, texts = list(dict.fromkeys([*thoughts, *texts])), []
            meta["ambiguous"] = True
        else:  # the clipped row's private text only filters; it is not this row's bytes
            clipped_thoughts, _, _, clipped_ng = _extract_parts(compact)
            non_genuine.update(clipped_ng)
            visible = [t for t in texts if not vis.overlaps_hidden(t, clipped_thoughts)]
            demoted = [t for t in texts if t not in visible]
            non_genuine.update(t for t in demoted if vis.overlaps_hidden(t, list(clipped_ng)))
            thoughts = list(dict.fromkeys([*thoughts, *demoted]))
            texts = visible
    clipped = join.truncated_fields(obj)
    call_meta = dict(meta)
    if clipped & _VISIBLE_FIELDS:
        meta["truncated"] = True
    if clipped & _CALL_FIELDS:
        call_meta["truncated"] = True
    return thoughts, texts, calls, call_meta, non_genuine


def read_transcript_files(
    transcript_rel: str | None,
    transcript_path: Path | None,
    full_rel: str | None,
    full_path: Path | None,
    *,
    seq_start: int = 0,
) -> Iterator[dict[str, Any]]:
    """Decode Antigravity ``transcript*.jsonl`` into ordered typed records."""
    primary_rel, primary = (
        (transcript_rel, transcript_path) if transcript_path else (full_rel, full_path)
    )
    if primary is None or primary_rel is None:
        return
    seq = seq_start
    cwd = None
    secondary = full_path if transcript_path else None
    for base_loc, start, end, raw, obj, compact in join.joined_rows(
        primary_rel, primary, full_rel, secondary
    ):
        pos = {"raw": raw, "byte_start": start, "byte_end": end}
        if obj is None:
            yield make_record(seq=seq, locator=base_loc, role=None, author=AuthorKind.SYSTEM,
                              text="", kind=MessageKind.META, meta={"unparseable": True}, **pos)
            seq += 1
            continue
        # A proven full-row match may carry just the missing prose, without the
        # workspace that was recorded alongside it in the compact log.
        cwd = _host_cwd(obj) or (compact and _host_cwd(compact)) or cwd
        rtype = join.rtype(obj)
        ts = iso_ts(next((obj[k] for k in ("created_at", "createdAt", "ts", "timestamp")
                          if obj.get(k) is not None), None))
        meta: dict[str, Any] = {
            "harness": "antigravity",
            "schema": "transcript-v1",
            "step_type": rtype,
        }
        for row in (obj, compact):
            name = first_str(row, "model")
            if not name or not name.strip() or join.truncated_fields(row) & {"model", "*"}:
                continue
            # Telemetry prefers the full row. Privacy checks inspect both model
            # fields, so a conflicting compact declaration cannot hide a local model.
            if meta.setdefault("model", name.strip()) != name.strip():
                meta["model_id"] = name.strip()
        if cwd:
            meta["cwd"] = cwd
        if rtype in join.USER_TYPES:
            content, author, kind = _user_parts(obj, compact, meta)
            yield make_record(seq=seq, locator=base_loc, role="user", author=author,
                              text=content, ts=ts, kind=kind, meta=meta, **pos)
            seq += 1
        elif rtype in join.PLANNER_TYPES:
            thoughts, texts, calls, call_meta, non_genuine = _planner_parts(obj, compact, meta)
            if any(vis.explicitly_hidden(o) for o in (obj, compact) if o is not None):
                non_genuine.update(thoughts)
                non_genuine.update(texts)
                texts = []
                calls = []
            tok = usage_tokens(obj)
            emitted = 0
            for idx, th in enumerate(thoughts):
                is_gen = (
                    th not in non_genuine
                    and not vis.overlaps_hidden(th, non_genuine)
                    and not meta.get("ambiguous")
                    and not meta.get("truncated")
                )
                rmeta = {**meta, "thinking": True, "genuine_thinking": is_gen}
                if not is_gen:
                    rmeta["hidden"] = True
                if emitted == 0 and tok:
                    rmeta.update(tok)
                yield make_record(seq=seq, locator=f"{base_loc}#t{idx}", role="assistant",
                                  author=AuthorKind.ASSISTANT, text=th, ts=ts,
                                  kind=MessageKind.THINKING, meta=rmeta,
                                  **pos)
                seq += 1
                emitted += 1
            for idx, txt in enumerate(texts):
                rmeta = {**meta, **tok} if (emitted == 0 and tok) else meta
                yield make_record(seq=seq, locator=f"{base_loc}#m{idx}", role="assistant",
                                  author=AuthorKind.ASSISTANT, text=txt, ts=ts,
                                  kind=MessageKind.META if meta.get("truncated")
                                  else MessageKind.TEXT, meta=rmeta, **pos)
                seq += 1
                emitted += 1
            for idx, tc in enumerate(calls):
                cmeta = {**call_meta, **tok} if (emitted == 0 and tok) else call_meta
                yield _call_record(tc, seq=seq, locator=f"{base_loc}#c{idx}", ts=ts,
                                   meta=cmeta)
                seq += 1
                emitted += 1
        elif rtype in _TOOL_RESULT_TYPES:
            nested_hid = any(
                isinstance(o.get(k), dict)
                and (vis.declared_hidden(o[k], type_keys=()) or vis.explicitly_hidden(o[k]))
                for o in (obj, compact)
                if o is not None
                for k in (*join.TOOL_FIELDS, "error")
            )
            tool_hidden = nested_hid or any(
                vis.declared_hidden(o, type_keys=()) or vis.explicitly_hidden(o)
                for o in (obj, compact)
                if o is not None
            )
            if tool_hidden:
                meta["hidden"] = True
                yield make_record(
                    seq=seq,
                    locator=base_loc,
                    role="tool",
                    author=AuthorKind.SYSTEM,
                    text="",
                    ts=ts,
                    kind=MessageKind.META,
                    meta=meta,
                    **pos,
                )
                seq += 1
                continue
            status, failed = _tool_status(obj, rtype)
            meta.update(status)
            if join.truncated_fields(obj) & join.TOOL_WANTED:  # unresolved: no outcome
                meta["truncated"] = True
                kind = MessageKind.META
            else:
                kind = MessageKind.ERROR if failed else MessageKind.TOOL_IO
            yield make_record(seq=seq, locator=base_loc, role="tool",
                              author=AuthorKind.TOOL_RESULT, text=_tool_text(obj), ts=ts,
                              kind=kind, meta=meta, **pos)
            seq += 1
        else:
            text = first_str(obj, "content", "message", "text") or ""
            if rtype not in _SYSTEM_TYPES:
                meta["unknown_step"] = True
            kind = MessageKind.META
            if vis.declared_hidden(obj):
                meta.update(hidden=True, thinking=True, genuine_thinking=False)
                text = text or "\n".join(vis.hidden_bodies(obj))
                kind = MessageKind.THINKING
            yield make_record(seq=seq, locator=base_loc, role="system",
                              author=AuthorKind.HARNESS_INJECTED, text=text, ts=ts, kind=kind,
                              meta=meta, **pos)
            seq += 1


__all__ = ["is_admitted_brain_member", "is_skipped_brain_rel", "read_transcript_files"]
