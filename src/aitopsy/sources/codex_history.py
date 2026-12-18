"""Codex thread-history database (``thread_history_*.sqlite``: ``thread_items``).

Codex keeps one ``item_json`` per user or agent message, reasoning block, command, file
change, tool call, hook prompt or notice of a thread, and removes the thread's rollout
file once it has been migrated here. :func:`thread_records` reads one thread in
``rollout_ordinal`` order; :func:`decode_item` turns one payload into plain row dicts
(``locator``, ``role``, ``author``, ``kind``, ``text``, ``raw``, ``meta``) in the style of
:mod:`aitopsy.sources.t3_items`.

**A user message is never typed on this store's word alone.** Whether a person, a parent
agent or a script wrote a prompt depends on how the thread was started, which only the
state index records. A user message that carries no injected-context or peer marker is
therefore ``human_pasted`` and flagged :data:`PENDING_ORIGIN`; ingest lifts or lowers it
once it knows the thread's origin (:mod:`aitopsy.pipeline.codex_binding`).

**No workspace is asserted.** A command's ``cwd`` can be any subdirectory, so it is kept
as ``command_cwd``, outside :data:`aitopsy.evidence.provenance.TRUSTED_PATH_KEYS`. The
thread's workspace also comes from the state index.

An item that declares itself hidden or private reasoning, by a flag, a channel, a
visibility or its ``kind``, becomes a hidden record
(:func:`aitopsy.sources._visibility.privatize`) and keeps no telemetry. **Text is an
allowlist.** A user message is read by :func:`user_text` (strings, and text blocks whose
``text`` is a string) and tool output by :func:`visible_text` (the same, below containers
that declare nothing private). A block is a text block only when both its ``type`` and its
``kind`` are text labels or absent: a block that either one calls an image, audio, a
resource or anything unknown is not text, whatever else it holds, and a ``type`` or
``kind`` that is not a string makes it nothing at all. Nothing structured is ever
serialized, so audio or image data, an unrecognized result shape and a private block never
become text. **A tool result that is a JSON document in a string is read as the structure
it encodes** (:func:`result_text`): an object, an array, or a string literal that itself
holds one, to any depth this module walks, so a private block cannot hide inside an
encoded string, however often it was encoded. **This fails closed.** A string whose first
character, after any leading whitespace, control, format or combining characters and
blank fillers, is ``[``, ``{`` or ``"`` is taken for a document: it must parse
completely, at every layer and within this module's bounds, or the whole string
contributes nothing. It is never shown as it
stands, so a result that is prose and merely opens with a bracket or a quote
(``[failed] build``) is lost too; that is the price of never guessing which broken
document is harmless. Its siblings are read on their own, and prose that opens with
anything else stays. **An object that writes a key twice is closed.** JSON lets a
document repeat a key, and a parser keeps the last value, so ``"hidden": true`` followed by
``"hidden": false`` would read as visible. Which value was meant cannot be told: such an
object, in an item or in an encoded result, is read as a container that declares itself
hidden (:func:`loads`), and an item that is such an object as a whole is unparseable. Its
siblings are read on their own. **A visibility key with an unclear value closes its
object too**: ``hidden`` set to ``1.0``, a list or an unknown word, ``visible`` set to
anything but a plain yes, a ``visibility`` this reader has no word for
(:func:`_unclear`). Only a plain yes or no is a declaration to rely on.
Only the output of a shell command is literal text:
Codex stores it as the plain stream the command wrote. **Reasoning is read the same
way**: its strings and the ``text`` of its parts, never a tool call a part may hold.
**Tool arguments are never shown**: a call is recorded by the tool's name alone, because
arguments are arbitrary structures that can hide content at any depth or inside a JSON
string. A file change, a hook fragment or a search result that declares itself private, or
calls itself anything but the few words this reader knows for it, is skipped on its own,
and a thread id is kept only when it is a bounded identifier. **An item type is a bounded
label or nothing.** An item whose type this module does not know, or whose type is not a
short plain label,
yields one flagged ``META`` row with no text, and only a valid label is kept in its
metadata, so the item stays counted without guessing at its body.
"""

from __future__ import annotations

import json
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Iterator, Mapping
from functools import lru_cache
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind
from aitopsy.snapshot.sqlite_backup import column_names
from aitopsy.sources import _visibility as vis
from aitopsy.sources._base import make_record
from aitopsy.sources._util import (
    canonical,
    first_str,
    iso_ts,
    peer_thread,
    tool_meta,
)

SCHEMA = "thread-history-v1"
ITEMS, TURNS = "thread_items", "thread_turns"
ITEM_COLUMNS = frozenset(
    {"thread_id", "turn_id", "item_id", "rollout_ordinal", "created_at_ms", "item_type",
     "item_json"}
)
STORE_FLAG = "thread_history"  # on every record of this store
PENDING_ORIGIN = "author_pending_origin"
MAX_THREAD_IDS = 50
_TEXT_BLOCKS = frozenset({"", "text", "outputtext", "inputtext", "textresult"})
_TEXT_KEYS = ("text", "message")
_MEDIA_BLOCKS = frozenset({"image", "imageurl", "inputimage", "localimage", "file", "document"})
_MAX_DEPTH, _MAX_ITEMS = 6, 500
# What a file change, a search result and a hook fragment may call themselves and still
# be read: an allowlist, like everything else here. Anything else is skipped on its own.
_CHANGE_KINDS = frozenset({
    "add", "added", "create", "created", "update", "updated", "modify", "modified", "edit",
    "patch", "delete", "deleted", "remove", "removed", "rename", "renamed", "move", "moved",
    "copy"})
_RESULT_KINDS = _TEXT_BLOCKS | frozenset({
    "result", "searchresult", "websearchresult", "webresult", "web", "link", "url", "page",
    "organic"})
_FRAGMENT_KINDS = _TEXT_BLOCKS | frozenset({"fragment", "prompt", "hookprompt", "note"})
_TYPE_LABEL = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")
# How a string that is taken for a JSON document opens: an object, an array, a string literal.
_OPENERS = ("[", "{", '"')
# What may precede a document without being prose: every separator, control, format,
# unassigned or private-use character and every combining mark (Unicode categories Z, C
# and M), and the letters and symbols that are rendered as a blank.
_BLANK_LETTERS = frozenset("\u115f\u1160\u3164\uffa0\u2800")
_MAX_ENCODED_CHARS = 2_000_000
_TELEMETRY = ("tool", "command", "path", "approval", "exit_code", "command_cwd", "call_id",
              "receiver_thread_ids", "child_thread_id", "agent_path", "peer_thread_id")
UserAuthor = Callable[[str], AuthorKind]


class _Ambiguous(dict):  # type: ignore[type-arg]
    """An object whose document wrote a key twice: closed, like one that says ``hidden``."""


def _pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    found: dict[str, Any] = {}
    for key, value in pairs:
        if key in found:
            return _Ambiguous(hidden=True)  # nothing of it is kept, whichever value was meant
        found[key] = value
    return found


def loads(document: str | bytes) -> Any:
    """``json.loads`` that does not let a repeated key overwrite an earlier one: an object
    that repeats a key becomes an empty container declaring itself hidden."""
    return json.loads(document, object_pairs_hook=_pairs)


def is_history_db(tables: set[str], conn: sqlite3.Connection) -> bool:
    """Both tables with every column this module queries (anything else is unsupported)."""
    return (
        {ITEMS, TURNS} <= tables
        and set(column_names(conn, ITEMS)) >= ITEM_COLUMNS
        and "thread_id" in column_names(conn, TURNS)
    )


def thread_ids(conn: sqlite3.Connection) -> list[str]:
    """Every thread with a turn or an item, so a thread holding no item is still listed."""
    rows = conn.execute(
        f"SELECT thread_id FROM {TURNS} UNION SELECT thread_id FROM {ITEMS} ORDER BY 1")
    return [str(r[0]) for r in rows if r[0]]


def locator_for(thread_id: str, item_id: Any = None) -> str:
    base = f"{ITEMS}/thread_id={thread_id}"
    return base if item_id is None else f"{base}/item_id={item_id}"


def thread_records(conn: sqlite3.Connection, thread_id: str, user_author: UserAuthor
                   ) -> Iterator[dict[str, Any]]:
    """Records of one thread in ``rollout_ordinal`` order (ties by item id)."""
    seq = 0
    rows = conn.execute(
        f"SELECT item_id, turn_id, created_at_ms, item_json FROM {ITEMS} WHERE thread_id = ? "
        "ORDER BY rollout_ordinal, item_id", (thread_id,))
    for item_id, turn_id, created_ms, item_json in rows:
        locator = locator_for(thread_id, item_id)
        base = {"harness": "codex", STORE_FLAG: True}
        if vis.bounded_id(turn_id):
            base["turn_id"] = str(turn_id)
        try:
            payload = loads(item_json) if isinstance(item_json, str | bytes) else None
        except (ValueError, RecursionError):
            payload = None
        if not isinstance(payload, dict) or isinstance(payload, _Ambiguous):
            yield make_record(seq=seq, locator=locator, role=None, author=AuthorKind.SYSTEM,
                              text="", ts=iso_ts(created_ms), kind=MessageKind.META,
                              meta={**base, "unparseable": True})
            seq += 1
            continue
        try:
            raw = canonical(payload)
        except (ValueError, RecursionError, TypeError):
            raw = None  # hashed from role, text and time instead
        for row in decode_item(payload, locator, base, user_author=user_author):
            author, kind, meta = row["author"], row["kind"], row["meta"]
            if row.get("privacy") and (
                row["privacy"] == vis.HIDDEN or kind is not MessageKind.THINKING
            ):
                author, kind, hidden = vis.privatize(author, row["privacy"])
                meta = {k: v for k, v in meta.items() if k not in _TELEMETRY}
                meta.update(hidden)
                if row["privacy"] == vis.HIDDEN:
                    meta["genuine_thinking"] = False
                meta.pop(PENDING_ORIGIN, None)  # hidden context is never a prompt
            yield make_record(seq=seq, locator=row["locator"], role=row["role"], author=author,
                              text=row["text"], ts=iso_ts(created_ms), raw=raw, kind=kind,
                              meta=meta)
            seq += 1


_YES, _NO = frozenset({"true", "yes", "1"}), frozenset({"false", "no", "0", ""})
_SHOWN = frozenset({"", "public", "visible", "shown", "all", "everyone", "default", "user"})


@lru_cache(maxsize=1024)
def _flag_kind(key: str) -> str:
    """What kind of visibility key ``key`` is for :mod:`aitopsy.sources._visibility`:
    ``"hides"`` (a true value hides), ``"thinks"`` (a true value marks private
    reasoning), ``"shows"`` (a false value hides), ``"names"`` (a visibility word) or
    ``""``."""
    flagged = vis.declared_privacy({key: True}, type_keys=())
    if flagged is not None:
        return "hides" if flagged == vis.HIDDEN else "thinks"
    if vis.declared_privacy({key: False}, type_keys=()) is not None:
        return "shows"
    return "names" if vis.declared_privacy({key: "hidden"}, type_keys=()) is not None else ""


def _unclear(value: Mapping[str, Any]) -> bool:
    """Does a visibility key of ``value`` carry something that is no plain yes or no?

    ``_visibility`` reads a true flag, ``visible: false`` and a hidden visibility word as
    private. Everything else it reads as visible, also ``"hidden": 1.0``, ``"hidden":
    [true]`` or ``"visible": 0``. Here such a value closes the object: a key that exists to
    say who may see the content, with a value nobody can read, is not a permission. A
    string or a structure beside a thought key is a thought body, which is never read as
    text anyway; only a number that is no plain ``0`` is unclear there.
    """
    for key, said in value.items():
        kind = _flag_kind(key) if isinstance(key, str) and len(key) <= 64 else ""
        if not kind or said is None or isinstance(said, bool):
            continue
        if vis.declared_privacy({key: said}, type_keys=()) is not None:
            continue  # read as private already
        word = said.strip().lower() if isinstance(said, str) else None
        zero, one = (isinstance(said, int) and said == n for n in (0, 1))
        if kind == "thinks":
            plain = zero or not isinstance(said, int | float)
        elif kind == "hides":
            plain = zero or word in _NO
        elif kind == "shows":
            plain = one or word in _YES
        else:
            plain = word is not None and vis.label(word) in _SHOWN
        if not plain:
            return True
    return False


def _private(value: Any) -> bool:
    """A container that declares itself hidden or private reasoning, or whose visibility
    declaration cannot be read (its subtree is closed)."""
    return isinstance(value, Mapping) and (
        vis.private_block(value) or vis.declared_privacy(value) is not None
        or _unclear(value))


def block_kind(block: Mapping[str, Any]) -> str | None:
    """What a content block is: ``"text"``, a media label, or ``None`` (not readable).

    Both ``type`` and ``kind`` are declarations. Each must be a text label or absent for
    the block to be text; a media label on either makes it that medium; anything else,
    and a declaration that is not a string, makes the block unreadable.
    """
    found: set[str] = set()
    for key in ("type", "kind"):
        value = block.get(key)
        if value is None:
            continue
        if not isinstance(value, str):
            return None
        name = vis.label(value)
        if not name and value.strip():
            return None  # a declaration that is no label at all ("???", another script)
        found.add(name)
    if found <= _TEXT_BLOCKS:
        return "text"
    media = sorted(found & _MEDIA_BLOCKS)
    return media[0] if media and found <= (_TEXT_BLOCKS | _MEDIA_BLOCKS) else None


def _declares(value: Mapping[str, Any], allowed: frozenset[str], *,
              structured: bool = False) -> bool:
    """Is every ``type`` and ``kind`` the mapping declares one of ``allowed``?

    An absent declaration is fine. ``structured`` also takes the ``type`` of a declaration
    that is itself a mapping (a file change's ``{"type": "update"}``). A word outside the
    list, a label that normalizes to nothing and any other value make the mapping
    unreadable: it may be an image, audio or something this reader has never seen.
    """
    for key in ("type", "kind"):
        declared = value.get(key)
        if structured and isinstance(declared, Mapping):
            declared = declared.get("type")
        if declared is None or declared == "":
            continue
        name = vis.label(declared) if isinstance(declared, str) else ""
        if not name or name not in allowed:  # no label at all, or not one of ours
            return False
    return True


def _readable(value: Any, allowed: frozenset[str]) -> bool:
    """A search result or hook fragment that declares nothing private and calls itself
    nothing but what ``allowed`` lists."""
    return isinstance(value, dict) and not _private(value) and _declares(value, allowed)


def visible_text(value: Any, depth: int = 0, *, encoded: bool = False) -> str:
    """The visible text of a tool output: strings and text blocks, and nothing else.

    A mapping is a text block when :func:`block_kind` says so; its ``text`` or ``message``
    string is taken, else its ``content`` is read the same way. A private container closes
    its whole subtree. Any other shape contributes nothing: this never falls back to
    serializing a structure. With ``encoded``, a string holding a JSON document is read as
    that document (:func:`result_text`).
    """
    if isinstance(value, str):
        return _decoded(value, depth) if encoded else value
    if depth > _MAX_DEPTH:
        return ""
    if isinstance(value, list):
        parts = (visible_text(v, depth + 1, encoded=encoded) for v in value[:_MAX_ITEMS])
        return "\n".join(p for p in parts if p)
    if not isinstance(value, Mapping) or _private(value):
        return ""
    if block_kind(value) != "text":
        return ""  # audio, image, resource...: data, never text
    for key in _TEXT_KEYS:
        if isinstance(value.get(key), str):
            return _decoded(value[key], depth + 1) if encoded else value[key]
    return visible_text(value.get("content"), depth + 1, encoded=encoded)


def _unpadded(text: str) -> str:
    """``text`` without the invisible characters it starts with (blanks of any script, a
    byte-order mark, zero-width and combining marks, blank fillers): none of them may keep
    a document from being recognized."""
    for at, char in enumerate(text):
        if not (char.isspace() or char in _BLANK_LETTERS
                or unicodedata.category(char)[0] in "ZCM"):
            return text[at:]
    return ""


def _decoded(text: str, depth: int) -> str:
    """``text``, or what it encodes when it opens like a JSON object, array or string
    literal. Such a string must parse completely within this module's bounds; if it does
    not, nothing of it is shown (the module docstring: this fails closed)."""
    body = _unpadded(text)
    if not body.startswith(_OPENERS):
        return text  # ordinary prose
    if depth > _MAX_DEPTH or len(body) > _MAX_ENCODED_CHARS:
        return ""
    try:
        value = loads(body)
    except (ValueError, RecursionError):
        return ""  # cut off, followed by more text, too deep, or prose behind a bracket
    if isinstance(value, str):  # a string literal: what it holds may be encoded again
        return _decoded(value, depth + 1)
    if not isinstance(value, list | dict):
        return ""
    return visible_text(value, depth + 1, encoded=True)


def thought_text(value: Any, depth: int = 0) -> str:
    """The text of a reasoning body: its strings and the ``text`` of its parts.

    Reasoning is private, so its parts are read whatever they declare, but only their own
    words: a tool call or any other structure a part may hold is never serialized.
    """
    if isinstance(value, str):
        return value
    if depth > _MAX_DEPTH:
        return ""
    if isinstance(value, list):
        parts = (thought_text(v, depth + 1) for v in value[:_MAX_ITEMS])
        return "\n".join(p for p in parts if p)
    if not isinstance(value, Mapping):
        return ""
    btype_lbl = vis.label(str(value.get("type") or value.get("kind") or ""))
    if vis.explicitly_hidden(value) or _unclear(value) or btype_lbl.startswith("redacted"):
        return ""
    for key in ("text", "summary", "content"):
        found = thought_text(value.get(key), depth + 1) if key in value else ""
        if found:
            return found
    return ""


def result_text(value: Any) -> str:
    """The visible text of a tool result or error, whose strings may hold JSON documents.

    The same allowlist as :func:`visible_text`, applied to the decoded structure too, so a
    private or binary block inside an encoded string is as closed as outside one.
    """
    return visible_text(value, encoded=True)


def user_text(content: Any) -> str:
    """The visible text of a user message: its strings and its text blocks, in order.

    A block counts only when it declares nothing private, its type is a text type (or
    absent) and its ``text`` is a string. A media block leaves a bracketed marker. Any
    other block, and any ``text`` that is itself a structure, contributes nothing.
    """
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in (content if isinstance(content, list) else [])[:_MAX_ITEMS]:
        if isinstance(block, str):
            parts.append(block)
        elif isinstance(block, Mapping) and not _private(block):
            kind = block_kind(block)
            if kind == "text" and isinstance(block.get("text"), str):
                parts.append(block["text"])
            elif kind is not None and kind != "text":
                parts.append(f"[{kind}]")
    return "\n".join(p for p in parts if p)


def _row(locator: str, role: str, author: AuthorKind, kind: MessageKind, text: str,
         meta: dict[str, Any]) -> dict[str, Any]:
    return {"locator": locator, "role": role, "author": author, "kind": kind, "text": text,
            "meta": meta}


def _tool_pair(loc: str, payload: dict[str, Any], meta: dict[str, Any], call: str,
               text: str | None, telemetry: dict[str, Any]) -> list[dict[str, Any]]:
    """The call row and, when ``text`` (already visible text) is not empty, its result."""
    meta = {**meta, **telemetry}
    call_id = vis.bounded_id(payload.get("id"))
    if call_id:
        meta["call_id"] = call_id  # pairs the two rows of one item
    rows = [_row(f"{loc}#/input", "assistant", AuthorKind.TOOL_CALL, MessageKind.TOOL_IO, call,
                 meta)]
    if text:
        rows.append(_row(f"{loc}#/output", "tool", AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO,
                         text, dict(meta)))
    return rows


def decode_item(payload: dict[str, Any], locator: str, base: dict[str, Any], *,
                user_author: UserAuthor) -> list[dict[str, Any]]:
    """Translate one ``item_json`` payload into zero or more record rows.

    ``user_author`` is the adapter's marker rule for a user-role text (injected context,
    peer banner). Its ``human_typed`` answer is recorded as pending, never as typed.
    """
    exp_hid = vis.explicitly_hidden(payload) or _unclear(payload)
    rows = _decode_item(payload, locator, base, user_author)
    # ``kind`` declares private reasoning as a flag does; the item ``type`` is handled below.
    privacy = (
        vis.HIDDEN
        if exp_hid
        else vis.declared_privacy(payload, type_keys=("kind",))
    )
    if privacy is not None:
        for row in rows:
            row["privacy"] = privacy
    return rows


def _decode_item(payload: dict[str, Any], locator: str, base: dict[str, Any],
                 user_author: UserAuthor) -> list[dict[str, Any]]:
    declared = payload.get("type")
    if declared is None or declared == "":
        return []
    if not isinstance(declared, str) or not _TYPE_LABEL.fullmatch(declared):
        # Not a label: nothing of it is kept, and nothing is guessed about the body.
        return [_row(locator, "system", AuthorKind.SYSTEM, MessageKind.META, "",
                     {**base, "unknown_item_type": True})]
    itype = declared
    meta = {**base, "item_type": itype}
    status = payload.get("status")
    if isinstance(status, str) and _TYPE_LABEL.fullmatch(status):
        meta["status"] = status
    if itype == "userMessage":
        text = user_text(payload.get("content"))
        author = user_author(text)
        if author is AuthorKind.HUMAN_TYPED:  # only the thread's origin can say so
            author = AuthorKind.HUMAN_PASTED
            meta[PENDING_ORIGIN] = True
        peer = vis.bounded_id(peer_thread(text)) if author is AuthorKind.PEER_AGENT else None
        if peer:
            meta["peer_thread_id"] = peer
        return [_row(locator, "user", author, MessageKind.TEXT, text, meta)]
    if itype in ("agentMessage", "plan"):
        phase = payload.get("phase")
        if isinstance(phase, str) and _TYPE_LABEL.fullmatch(phase):
            meta["phase"] = phase
        return [_row(locator, "assistant", AuthorKind.ASSISTANT, MessageKind.TEXT,
                     first_str(payload, "text") or "", meta)]
    if itype == "reasoning":
        is_gen = not vis.explicitly_hidden(payload) and not _unclear(payload)
        parts = [thought_text(payload.get(key)) for key in ("summary", "content")]
        joined = "\n".join(p for p in parts if p)
        rmeta = {**meta, "genuine_thinking": is_gen and bool(joined.strip())}
        if not is_gen:
            rmeta["hidden"] = True
        return [_row(locator, "assistant", AuthorKind.ASSISTANT, MessageKind.THINKING,
                     joined, rmeta)]
    if itype == "commandExecution":
        command = first_str(payload, "command") or ""
        if isinstance(payload.get("cwd"), str) and payload["cwd"]:
            meta["command_cwd"] = payload["cwd"]  # never a trusted workspace key
        output = payload.get("aggregatedOutput")  # the stream the command wrote: literal
        return _tool_pair(locator, payload, meta, f"shell({command})",
                          output if isinstance(output, str) else None,
                          tool_meta(tool="shell", command=command,
                                    exit_code=payload.get("exitCode")))
    if itype == "fileChange":
        listed = payload.get("changes")
        # A change is read when it calls itself an operation this reader knows, as a word
        # or as a structure, or nothing. One that calls itself an image, audio or anything
        # else is not a text diff.
        changes = [c for c in (listed if isinstance(listed, list) else [])[:_MAX_ITEMS]
                   if isinstance(c, dict) and not _private(c)
                   and _declares(c, _CHANGE_KINDS, structured=True)]
        text = "\n".join(f"file_change({first_str(c, 'path') or ''})\n"
                         f"{first_str(c, 'diff') or ''}".rstrip() for c in changes)
        return _tool_pair(locator, payload, meta, text, None,
                          tool_meta(tool="file_change",
                                    path=first_str(changes[0], "path") if changes else None))
    if itype == "mcpToolCall":
        name = ".".join(p for p in (first_str(payload, "server"), first_str(payload, "tool")) if p)
        # Arguments are never shown or mined for telemetry. The result is read as a whole,
        # so its own type and declaration are checked too.
        output = result_text(payload.get("result")) or result_text(payload.get("error"))
        return _tool_pair(locator, payload, meta, f"{name or 'tool'}()", output,
                          tool_meta(tool=name or "tool"))
    if itype == "functionCallOutput":
        name = ".".join(p for p in (first_str(payload, "namespace"), first_str(payload, "name"))
                        if p)
        return [_row(locator, "tool", AuthorKind.TOOL_RESULT, MessageKind.TOOL_IO,
                     result_text(payload.get("output")), {**meta, **tool_meta(tool=name)})]
    if itype == "webSearch":
        found = payload.get("results")
        results = [r for r in (found if isinstance(found, list) else [])[:_MAX_ITEMS]
                   if _readable(r, _RESULT_KINDS)]
        lines = []
        for result in results:
            head = " ".join(p for p in (first_str(result, "title"), first_str(result, "url")) if p)
            lines.extend(p for p in (head, first_str(result, "snippet")) if p)
        return _tool_pair(locator, payload, meta,
                          f"web_search({first_str(payload, 'query') or ''})",
                          "\n".join(lines), tool_meta(tool="web_search"))
    if itype == "collabAgentToolCall":
        listed = payload.get("receiverThreadIds")
        receivers = [r for r in (vis.bounded_id(t) for t in (
            listed if isinstance(listed, list) else [])[:MAX_THREAD_IDS]) if r]
        if receivers:
            meta["receiver_thread_ids"] = receivers
        name = f"collab.{first_str(payload, 'tool') or 'call'}"
        return _tool_pair(locator, payload, meta,
                          f"{name}({first_str(payload, 'prompt') or ''})", None,
                          tool_meta(tool=name))
    if itype in ("imageGeneration", "imageView"):
        name = "image_generation" if itype == "imageGeneration" else "image_view"
        path = first_str(payload, "savedPath", "path")
        subject = first_str(payload, "revisedPrompt") if itype == "imageGeneration" else path
        return _tool_pair(locator, payload, meta, f"{name}({subject or ''})", None,
                          tool_meta(tool=name, path=path))  # ``result`` is image data: no text
    if itype == "hookPrompt":
        listed = payload.get("fragments")
        fragments = [f for f in (listed if isinstance(listed, list) else [])[:_MAX_ITEMS]
                     if _readable(f, _FRAGMENT_KINDS)]
        text = "\n".join(first_str(f, "text") or "" for f in fragments).strip()
        return [_row(locator, "system", AuthorKind.HARNESS_INJECTED, MessageKind.META, text,
                     meta)]
    if itype == "contextCompaction":
        return [_row(locator, "system", AuthorKind.HARNESS_INJECTED, MessageKind.META,
                     "compaction", {**meta, "compacted": True})]
    if itype == "subAgentActivity":
        child = vis.bounded_id(payload.get("agentThreadId"))
        if child:
            meta["child_thread_id"] = child
        return [_row(locator, "system", AuthorKind.SYSTEM, MessageKind.META,
                     f"subagent {first_str(payload, 'kind') or 'activity'}", meta)]
    if itype == "sleep":
        return [_row(locator, "system", AuthorKind.SYSTEM, MessageKind.META, "sleep", meta)]
    return [_row(locator, "system", AuthorKind.SYSTEM, MessageKind.META, "",
                 {**meta, "unknown_item_type": True})]


__all__ = [
    "ITEMS",
    "ITEM_COLUMNS",
    "PENDING_ORIGIN",
    "SCHEMA",
    "STORE_FLAG",
    "TURNS",
    "block_kind",
    "decode_item",
    "is_history_db",
    "locator_for",
    "result_text",
    "thought_text",
    "thread_ids",
    "thread_records",
    "user_text",
    "visible_text",
]
