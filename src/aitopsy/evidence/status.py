"""Bounded, typed tool-status signals shared by normalization, lineage and persistence.

:func:`~aitopsy.evidence.compaction.status_fields` reads the typed exit code, flags and
call/result ids. Adapters may also report a free-form step status (``"CANCELLED"``,
``"timed_out"``, ``"done"`` ...). :func:`tool_status_category` maps it onto a fixed set so
evidence never carries arbitrary adapter text, and so a cancelled, timed-out or still
running tool is never confused with an explicit success or with a missing status:

* ``succeeded`` -- an explicit success word (``success``, ``ok``, ``passed``);
* ``completed`` -- the tool ran to completion (``done``, ``completed``, ``finished``); the
  outcome still comes from ``exit_code`` / ``is_error`` and is *not* a success claim;
* ``failed`` / ``cancelled`` / ``timeout`` -- non-success outcomes;
* ``incomplete`` -- still running or pending: no outcome;
* ``other`` -- any other label (kept only as "a status was reported").
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

from aitopsy.evidence.compaction import status_fields

TOOL_STATUS_KEY = "tool_status"
TOOL_STATUS_CATEGORIES = (
    "succeeded", "completed", "failed", "cancelled", "timeout", "incomplete", "other",
)
NON_SUCCESS = frozenset({"failed", "cancelled", "timeout"})
_LABELS = {
    "succeeded": ("success", "succeeded", "successful", "ok", "passed", "pass"),
    "completed": ("done", "completed", "complete", "finished"),
    "failed": ("error", "errored", "failed", "failure", "fail"),
    "cancelled": ("cancelled", "canceled", "aborted", "interrupted", "killed", "stopped",
                  "rejected", "denied"),
    "timeout": ("timeout", "timedout", "expired", "deadlineexceeded"),
    "incomplete": ("running", "pending", "inprogress", "queued", "started", "waiting"),
}
_BY_LABEL = {label: cat for cat, labels in _LABELS.items() for label in labels}
_NON_ALPHA = re.compile(r"[^a-z]+")


def tool_status_category(value: Any) -> str | None:
    """Fixed category of an adapter step status (``None`` when absent or not a string)."""
    if isinstance(value, str) and value in TOOL_STATUS_CATEGORIES:
        return value  # already a category (re-read from evidence)
    if not isinstance(value, str) or not value.strip():
        return None
    label = _NON_ALPHA.sub("", value.strip().lower()[:64])
    if not label:
        return None
    return _BY_LABEL.get(label, "other")


def typed_status(*sources: Mapping[str, Any] | None) -> dict[str, Any]:
    """:func:`status_fields` plus the bounded ``tool_status`` category (first source wins)."""
    out = status_fields(*sources)
    for src in sources:
        if isinstance(src, Mapping) and (cat := tool_status_category(src.get(TOOL_STATUS_KEY))):
            out[TOOL_STATUS_KEY] = cat
            break
    return out


def is_non_success(status: Mapping[str, Any]) -> bool:
    """An explicit failure: ``is_error``, a non-zero exit or a failed/stopped category."""
    code = status.get("exit_code")
    return (status.get("is_error") is True
            or (isinstance(code, int) and not isinstance(code, bool) and code != 0)
            or status.get(TOOL_STATUS_KEY) in NON_SUCCESS)


__all__ = [
    "NON_SUCCESS",
    "TOOL_STATUS_CATEGORIES",
    "TOOL_STATUS_KEY",
    "is_non_success",
    "tool_status_category",
    "typed_status",
]
