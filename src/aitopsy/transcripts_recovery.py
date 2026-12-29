"""Recognize one interrupted Codex response in a frozen, resumed JSONL rollout.

Only the transcript mirror can accept an explicitly approved gap. The source
adapter and the evidence pipeline keep the original unparseable observation.
"""

from __future__ import annotations

import hashlib
import json
import re
from typing import Any

from aitopsy.domain.source import NativeChatRef, Snapshot
from aitopsy.sources._util import MAX_JSONL_LINE_BYTES, canonical

# A partial payload cannot supply identity, authorship, model, or text.
_RESPONSE = re.compile(
    rb'^\{"timestamp":"[^"\r\n]+","ordinal":([0-9]{1,18}),"type":"response_item","payload":'
)


def codex_gap(
    adapter: Any, snap: Snapshot, ref: NativeChatRef, record: dict[str, Any],
) -> tuple[str, int] | None:
    """Bind approval to the store, session, member and bytes through the resume event.

    Later appends can add turns. A different prefix, replacement fragment or
    different resume event needs a new decision. Never propose an oversized row.
    """
    if adapter.adapter_id != "codex" or not ref.locator.endswith(".jsonl"):
        return None
    start, end = record.get("byte_start"), record.get("byte_end")
    if not start or not end or not 1 < end - start <= MAX_JSONL_LINE_BYTES:
        return None
    if (end - 1) % 4096:
        return None
    path = adapter.frozen_path(snap, ref.locator)
    if path is None:
        return None
    with path.open("rb") as stream:
        stream.seek(start)
        torn = stream.read(end - start)
        match = _RESPONSE.match(torn)
        if not match or not torn.endswith(b"\n"):
            return None
        resume = stream.readline(MAX_JSONL_LINE_BYTES + 1)
        if not resume.endswith(b"\n"):
            return None
        obj = json.loads(resume)
        if not (isinstance(obj, dict) and obj.get("type") == "event_msg"
                and type(obj.get("ordinal")) is int and obj["ordinal"] == int(match[1])
                and isinstance(obj.get("payload"), dict)
                and obj["payload"].get("type") == "task_started"):
            return None
        h = hashlib.sha256(canonical(
            ["codex-gap-v1", ref.store_id, ref.native_id, ref.locator, start, end]
        ))
        stream.seek(0)
        remaining = start
        while remaining:
            chunk = stream.read(min(remaining, 1024**2))
            if not chunk:
                return None
            h.update(chunk)
            remaining -= len(chunk)
        h.update(torn)
        h.update(resume)
    return h.hexdigest(), int(record["locator"].rsplit("#L", 1)[1])
