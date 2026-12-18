"""Lightweight stdlib decoders for Gemini Takeout and Perplexity thread exports.

Both formats are untrusted user downloads. Decoders are pure functions over parsed
JSON that return :class:`ExportChat` objects (or nothing when the layout is not
recognized, so the caller can report the blob as unsupported instead of inventing
an empty "ready" store).

* Gemini Takeout ``My Activity/Gemini Apps/MyActivity.json``: a list of activity
  items (``header``, ``title`` = ``"Prompted <prompt>"``, ``time``,
  ``safeHtmlItem[].html`` = response). Takeout has no conversation ids, so items
  are grouped into one chat per UTC day, ordered by time.
* Perplexity: a list of threads (or ``{"threads": [...]}``), each with an id
  (``uuid``/``id``/``thread_id``/``slug``), ``title`` and turns under
  ``entries``/``messages``/``turns`` holding ``query``/``answer`` pairs or
  ``role``/``content`` messages.
"""

from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from typing import Any

from aitopsy.sources import _visibility as vis
from aitopsy.sources._util import content_privacy, first_str, flatten_content, iso_ts

_TAG_RE = re.compile(r"<[^>]+>")
_BREAK_RE = re.compile(r"(?i)<\s*(?:br|/p|/div|/li|/h\d)\s*/?>")
_PROMPT_PREFIX = "Prompted "
_THREAD_ID_KEYS = ("uuid", "id", "thread_id", "threadId", "slug", "frontend_uuid")
_TURN_LIST_KEYS = ("entries", "messages", "turns", "queries")
_QUERY_KEYS = ("query", "question", "query_str", "prompt", "user_query")
_ANSWER_KEYS = ("answer", "response", "text", "answer_text", "final_answer")


@dataclass(frozen=True, slots=True)
class ExportTurn:
    role: str
    text: str
    ts: str | None
    pointer: tuple[Any, ...]
    # What the entry declares about its visibility (see ``_visibility.declared_privacy``).
    privacy: str | None = None


@dataclass(frozen=True, slots=True)
class ExportChat:
    native_id: str
    title: str | None
    turns: tuple[ExportTurn, ...] = field(default_factory=tuple)


def html_to_text(value: str) -> str:
    text = _BREAK_RE.sub("\n", value)
    text = html.unescape(_TAG_RE.sub("", text))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def _is_gemini_item(item: Any) -> bool:
    if not isinstance(item, dict) or not isinstance(item.get("title"), str):
        return False
    products = item.get("products") if isinstance(item.get("products"), list) else []
    header = str(item.get("header") or "")
    return "Gemini" in header or any("Gemini" in str(p) for p in products)


def decode_gemini_takeout(data: Any) -> list[ExportChat]:
    """Group Gemini Apps activity items into one chat per UTC day."""
    if not isinstance(data, list):
        return []
    days: dict[str, list[ExportTurn]] = {}
    for idx, item in enumerate(data):
        if not _is_gemini_item(item):
            continue
        ts = iso_ts(item.get("time"))
        day = (ts or "unknown")[:10]
        title = str(item["title"])
        ipriv = (
            vis.HIDDEN
            if vis.explicitly_hidden(item)
            else vis.declared_privacy(item, type_keys=())
        )
        turns = days.setdefault(day, [])
        if title.startswith(_PROMPT_PREFIX):
            prompt = title[len(_PROMPT_PREFIX):].strip()
            turns.append(ExportTurn("user", prompt, ts, (idx, "title"), ipriv))
        else:
            turns.append(ExportTurn("system", title, ts, (idx, "title"), ipriv))
        for hidx, block in enumerate(item.get("safeHtmlItem") or []):
            if isinstance(block, dict) and isinstance(block.get("html"), str):
                bpriv = (
                    vis.HIDDEN
                    if (vis.explicitly_hidden(item) or vis.explicitly_hidden(block))
                    else vis.strongest(ipriv, vis.declared_privacy(block, type_keys=()))
                )
                answer = html_to_text(block["html"])
                if answer:
                    turns.append(ExportTurn("assistant", answer, ts,
                                            (idx, "safeHtmlItem", hidx, "html"), bpriv))
    chats = []
    for day, turns in sorted(days.items()):
        order = {id(t): n for n, t in enumerate(turns)}  # prompt before its response
        ordered = sorted(turns, key=lambda t: (t.ts or "", t.pointer[0], order[id(t)]))
        chats.append(ExportChat(f"gemini:{day}", f"Gemini Apps {day}", tuple(ordered)))
    return chats


def _thread_list(data: Any) -> list[Any] | None:
    if isinstance(data, dict):
        for key in ("threads", "conversations", "data"):
            if isinstance(data.get(key), list):
                return data[key]
        return [data] if any(isinstance(data.get(k), list) for k in _TURN_LIST_KEYS) else None
    return data if isinstance(data, list) else None


def _entry_turns(entry: Any, base: tuple[Any, ...]) -> list[ExportTurn]:
    if not isinstance(entry, dict):
        return []
    ts = iso_ts(entry.get("created_at") or entry.get("updated_datetime") or entry.get("timestamp"))
    role = first_str(entry, "role", "author")
    if role:
        content = entry.get("content", entry.get("text"))
        privacy = vis.strongest(vis.declared_privacy(entry), content_privacy(content))
        text = content if isinstance(content, str) else flatten_content(
            content, include_private=privacy is not None)[0]
        return [ExportTurn(role.lower(), text, ts, (*base, "content"), privacy)] if text else []
    out = []
    privacy = vis.declared_privacy(entry)  # a hidden entry hides its query and its answer
    query = first_str(entry, *_QUERY_KEYS)
    if query:
        out.append(ExportTurn("user", query, ts, (*base, "query"), privacy))
    answer = first_str(entry, *_ANSWER_KEYS)
    if answer is None and isinstance(entry.get("blocks"), list):
        answer = flatten_content(entry["blocks"])[0] or None
    if answer:
        out.append(ExportTurn("assistant", answer, ts, (*base, "answer"), privacy))
    return out


def decode_perplexity(data: Any) -> list[ExportChat]:
    threads = _thread_list(data)
    if not threads:
        return []
    chats: list[ExportChat] = []
    for tidx, thread in enumerate(threads):
        if not isinstance(thread, dict):
            continue
        key = next((k for k in _TURN_LIST_KEYS if isinstance(thread.get(k), list)), None)
        if key is None:
            continue
        turns: list[ExportTurn] = []
        for eidx, entry in enumerate(thread[key]):
            turns.extend(_entry_turns(entry, (tidx, key, eidx)))
        if not turns:
            continue
        native = first_str(thread, *_THREAD_ID_KEYS) or f"thread-{tidx}"
        chats.append(ExportChat(f"perplexity:{native}", first_str(thread, "title", "name"),
                                tuple(turns)))
    return chats


DECODERS = {"gemini": decode_gemini_takeout, "perplexity": decode_perplexity}
MAIN_FILES = {"gemini": ("myactivity.json",), "perplexity": ("threads.json",)}


def is_main_file(provider: str, rel: str) -> bool:
    name = rel.rsplit("/", 1)[-1].lower()
    if provider == "gemini":
        return name in MAIN_FILES["gemini"] and "gemini" in rel.lower()
    return name in MAIN_FILES.get(provider, ()) or (
        name.endswith(".json") and "perplexity" in rel.lower()
    )


__all__ = [
    "DECODERS",
    "MAIN_FILES",
    "ExportChat",
    "ExportTurn",
    "decode_gemini_takeout",
    "decode_perplexity",
    "html_to_text",
    "is_main_file",
]
