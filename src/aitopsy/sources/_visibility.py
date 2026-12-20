"""Adapter-side visibility and typed-status readers (declared structure only, no prose).

Private reasoning reaches adapters under many labels: ``thought``/``thinking`` flags,
``reasoning``/``analysis`` bodies, typed ``thinking``/``redacted_thinking`` blocks,
``analysis`` channels and visually hidden messages. These helpers read only what a
transport *declares* (keys, block types, flags, channels) so every adapter applies one
conservative policy: whatever any label declares hidden is private, and nothing is
inferred from the wording of a message.

The typed readers mirror the evidence-layer status contract: an ``int`` exit code
(``0`` kept, booleans and junk dropped), real booleans only, and bounded call/result
identifiers. Anything untyped stays out of record ``meta``.

Two levels are told apart. A *container* (a whole message, row, envelope or response)
is private only when it declares so itself (:func:`declared_privacy`: a type label, a
true flag, a private channel or a hidden visibility); a thought body stored *beside*
the visible text of a container (``{"message": "...", "thinking": "..."}``) hides only
that body, which adapters never read as text. A *block* inside a content array is
private when it declares so or carries a non-empty thought body (:func:`private_block`),
so a typed thinking block never joins the visible text of its message.
:func:`privatize` turns a container's declaration into the record contract the evidence
layer already honours: ``THINKING`` (reasoning of an assistant) or ``META`` kinds, a
``hidden`` flag, and never a typed human author.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from functools import lru_cache
from typing import Any

from aitopsy.domain.evidence import AuthorKind, MessageKind

# Normalized (lowercase, alphanumeric only) labels that declare private reasoning when
# used as a block/part type or as a body key.
THOUGHT_LABELS = frozenset({
    "thinking", "thought", "thoughts", "reasoning", "analysis", "reasoningcontent",
    "reasoningtext", "reasoningsummary", "thinkingtext", "thinkingsummary", "thoughttext",
    "redactedthinking", "redactedreasoning", "chainofthought",
})
# Flag keys whose true value declares the whole object private reasoning
# (``{"thought": true, "text": ...}``) or hidden from the conversation.
_THOUGHT_FLAGS = frozenset({
    "thought", "thinking", "reasoning", "analysis", "isthought", "isthinking",
    "isreasoning", "isanalysis",
})
_HIDDEN_FLAGS = frozenset({"hidden", "ishidden", "isvisuallyhiddenfromconversation"})
# Every key label that can declare visibility (all other keys are skipped cheaply).
_DECLARING_KEYS = _THOUGHT_FLAGS | _HIDDEN_FLAGS | {"channel", "visible", "visibility"}
HIDDEN_CHANNELS = frozenset({"analysis", "thinking", "reasoning", "thought"})
# :func:`declared_privacy` results: declared private reasoning, or declared hidden.
REASONING = "thinking"
HIDDEN = "hidden"
_HIDDEN_VISIBILITY = frozenset({"hidden", "private", "internal", "none"})
_TRUE_WORDS = frozenset({"true", "yes", "1"})
_ID_RE = re.compile(r"[A-Za-z0-9_.:-]{1,128}")
_CODE_RE = re.compile(r"[+-]?\d{1,10}")
_CODE_BOUND = 2**31
_BODY_DEPTH = 4
_LABEL_RE = re.compile(r"[^a-z0-9]")
_LABEL_CACHE_CHARS = 64


@lru_cache(maxsize=4096)
def _short_label(value: str) -> str:
    return _LABEL_RE.sub("", value.lower())


def label(value: Any) -> str:
    """Normalized key or type label (``"reasoning_content"`` -> ``"reasoningcontent"``).

    Keys and type labels repeat across every block of an archive, so short ones are
    memoized (bounded); a long value is normalized directly and never retained.
    """
    if not isinstance(value, str):
        return ""
    return _short_label(value) if len(value) <= _LABEL_CACHE_CHARS else (
        _LABEL_RE.sub("", value.lower()))


def flag_true(value: Any) -> bool:
    """A declared true flag: ``True``, the int ``1`` or ``"true"``/``"yes"``/``"1"``."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value == 1
    return isinstance(value, str) and value.strip().lower() in _TRUE_WORDS


_REDACTED_TYPE_KEYS = ("type", "kind", "content_type", "contentType", "part_type", "item_type")
_DEFAULT_TYPE_KEYS = ("type", "kind", "content_type", "contentType")


def is_redacted(obj: Any) -> bool:
    """True when ``obj`` declares a ``redacted*`` type/kind/content_type or non-empty body."""
    if not isinstance(obj, Mapping):
        return False
    for k in _REDACTED_TYPE_KEYS:
        val = obj.get(k)
        if isinstance(val, str) and label(val).startswith("redacted"):
            return True
    return any(
        v and isinstance(k, str) and label(k).startswith("redacted")
        for k, v in obj.items()
    )


def declared_privacy(
    obj: Any, *, type_keys: Iterable[str] = _DEFAULT_TYPE_KEYS
) -> str | None:
    """What ``obj`` declares about its own visibility: :data:`REASONING`, :data:`HIDDEN`
    or ``None``.

    Reasoning: a thought-labelled type, a true thought flag or a private channel. Hidden:
    a true hidden flag, ``visible: false`` or a hidden/private/internal visibility. Only
    keys and labels are read; a thought *body* beside visible text is not a declaration.
    """
    if not isinstance(obj, Mapping):
        return None
    if is_redacted(obj):
        return HIDDEN
    if any(label(obj.get(k)) in THOUGHT_LABELS for k in type_keys):
        return REASONING
    found: str | None = None
    for key, value in obj.items():
        name = label(key)
        if name not in _DECLARING_KEYS:
            continue
        if name in _THOUGHT_FLAGS and flag_true(value):
            return REASONING
        if name == "channel" and label(value) in HIDDEN_CHANNELS:
            return REASONING
        if (
            (name in _HIDDEN_FLAGS and flag_true(value))
            or (name == "visible" and (value is False or label(value) == "false"))
            or (name == "visibility" and label(value) in _HIDDEN_VISIBILITY)
        ):
            found = HIDDEN
    return found


def explicitly_hidden(obj: Any) -> bool:
    """True when ``obj`` explicitly declares a hidden flag, hidden/false visibility, or
    redacted block (takes precedence even when ``thought: true`` or ``thinking`` is present)."""
    if not isinstance(obj, Mapping):
        return False
    if is_redacted(obj):
        return True
    for key, value in obj.items():
        name = label(key)
        if (
            (name in _HIDDEN_FLAGS and flag_true(value))
            or (name == "visible" and (value is False or label(value) == "false"))
            or (name == "visibility" and label(value) in _HIDDEN_VISIBILITY)
        ):
            return True
    return False


def declared_hidden(
    obj: Any, *, type_keys: Iterable[str] = _DEFAULT_TYPE_KEYS
) -> bool:
    """True when ``obj`` declares itself private (type label, flag, channel, visibility)."""
    return declared_privacy(obj, type_keys=type_keys) is not None


def strongest(*privacies: str | None) -> str | None:
    """Combine declarations of nested containers (reasoning wins over hidden)."""
    found = [p for p in privacies if p]
    return REASONING if REASONING in found else (found[0] if found else None)


def private_block(block: Any) -> bool:
    """A content block that declares itself private or carries a non-empty thought body.

    Blocks are atomic: unlike a container, a block holding a thought body is private as
    a whole (the same rule as :func:`aitopsy.sources._blocks.category`).
    """
    if not isinstance(block, Mapping):
        return False
    if is_redacted(block) or explicitly_hidden(block):
        return True
    if any(label(block.get(k)) in THOUGHT_LABELS for k in _REDACTED_TYPE_KEYS):
        return True
    for key, value in block.items():
        name = label(key)
        if name in THOUGHT_LABELS and value:  # a thought body, or a true thought flag
            return True
        if name in _DECLARING_KEYS and declared_privacy({key: value}, type_keys=()):
            return True
    return False


def holds_private(value: Any, depth: int = 0) -> bool:
    """``value`` contains a private block or thought body (bounded structural walk).

    Lets an adapter fail closed before serializing unresolved structured output whose
    visible text came out empty.
    """
    if depth > _BODY_DEPTH * 2:
        return False
    if isinstance(value, Mapping):
        return private_block(value) or any(
            holds_private(v, depth + 1) for v in value.values()
            if isinstance(v, Mapping | list))
    if isinstance(value, list):
        if len(value) > 5000:
            return True
        return any(holds_private(v, depth + 1) for v in value[:5000]
                   if isinstance(v, Mapping | list))
    return False


def privatize(author: AuthorKind, privacy: str) -> tuple[AuthorKind, MessageKind, dict[str, Any]]:
    """Author, kind and meta flags of a record whose container declares ``privacy``.

    Reasoning of an assistant (or of its tool call) is ``THINKING``; everything else is
    ``META``. Both carry ``hidden: true`` (plus ``thinking: true`` for reasoning). Hidden
    context of a human is never typed or pasted input: it becomes ``harness_injected``.
    """
    if author.is_human:
        author = AuthorKind.HARNESS_INJECTED
    if privacy == REASONING and author in (AuthorKind.ASSISTANT, AuthorKind.TOOL_CALL):
        return author, MessageKind.THINKING, {"hidden": True, "thinking": True}
    return author, MessageKind.META, {"hidden": True}


_BODY_KEYS = frozenset({"text", "content", "summary", "value"})


def _texts_split(
    value: Any,
    all_out: list[str],
    non_gen: set[str],
    *,
    parent_non_gen: bool = False,
    depth: int = 0,
) -> None:
    if depth > _BODY_DEPTH:
        return
    if isinstance(value, str):
        if value.strip() and not flag_true(value):
            all_out.append(value)
            if parent_non_gen:
                non_gen.add(value)
        return
    if isinstance(value, list):
        for item in value:
            _texts_split(item, all_out, non_gen, parent_non_gen=parent_non_gen, depth=depth + 1)
        return
    if isinstance(value, Mapping):
        here_non_gen = parent_non_gen or explicitly_hidden(value)
        for key, item in value.items():
            k_lbl = label(key)
            if key in _BODY_KEYS or k_lbl in THOUGHT_LABELS:
                _texts_split(
                    item,
                    all_out,
                    non_gen,
                    parent_non_gen=(here_non_gen or k_lbl.startswith("redacted")),
                    depth=depth + 1,
                )


def hidden_bodies_split(obj: Any) -> tuple[list[str], set[str]]:
    """``(all_texts, non_genuine_texts)`` held under thought-labelled keys of ``obj``."""
    if not isinstance(obj, Mapping):
        return [], set()
    all_out: list[str] = []
    non_gen: set[str] = set()
    obj_non_gen = explicitly_hidden(obj)
    for key, value in obj.items():
        k_lbl = label(key)
        if k_lbl in THOUGHT_LABELS:
            _texts_split(
                value,
                all_out,
                non_gen,
                parent_non_gen=(obj_non_gen or k_lbl.startswith("redacted")),
            )
    return list(dict.fromkeys(all_out)), non_gen


def genuine_hidden_bodies(obj: Any) -> list[str]:
    """Thought-body strings of ``obj`` excluding hidden or redacted child items."""
    all_out, non_gen = hidden_bodies_split(obj)
    return [t for t in all_out if t not in non_gen]


def hidden_bodies(obj: Any) -> list[str]:
    """Text held under thought-labelled keys of ``obj`` (flags are not bodies)."""
    return hidden_bodies_split(obj)[0]


def overlaps_hidden(
    text: str, hidden: Iterable[str], *, prefix_chars: int = 16, contain_chars: int = 40
) -> bool:
    """``text`` repeats private text: equal, a clipped/extended copy, or embedding it.

    A short private phrase merely *occurring* in visible prose is not a repeat, so
    containment needs ``contain_chars`` and the prefix relation ``prefix_chars``.
    """
    body = text.strip()
    for item in hidden:
        secret = item.strip()
        if not secret:
            continue
        if body == secret:
            return True
        if min(len(body), len(secret)) >= prefix_chars and (
            body.startswith(secret) or secret.startswith(body)
        ):
            return True
        if len(secret) >= contain_chars and secret in body:
            return True
    return False


def typed_bool(value: Any) -> bool | None:
    """A real boolean, else ``None`` (``"false"`` or ``0`` are not status flags)."""
    return value if isinstance(value, bool) else None


def typed_code(value: Any) -> int | None:
    """Int exit code (``0`` kept); bools, fractional floats and junk are not codes."""
    if isinstance(value, bool):
        return None
    if isinstance(value, float):
        value = int(value) if value.is_integer() else None
    elif isinstance(value, str):
        value = int(value.strip()) if _CODE_RE.fullmatch(value.strip()) else None
    if isinstance(value, int) and -_CODE_BOUND <= value < _CODE_BOUND:
        return value
    return None


def bounded_id(value: Any) -> str | None:
    """A call/result identifier usable as typed evidence (bounded charset and length)."""
    if isinstance(value, bool) or not isinstance(value, str | int):
        return None
    text = str(value)
    return text if _ID_RE.fullmatch(text) else None


__all__ = [
    "HIDDEN",
    "HIDDEN_CHANNELS",
    "REASONING",
    "THOUGHT_LABELS",
    "bounded_id",
    "declared_hidden",
    "declared_privacy",
    "explicitly_hidden",
    "flag_true",
    "genuine_hidden_bodies",
    "hidden_bodies",
    "hidden_bodies_split",
    "holds_private",
    "is_redacted",
    "label",
    "overlaps_hidden",
    "private_block",
    "privatize",
    "strongest",
    "typed_bool",
    "typed_code",
]
