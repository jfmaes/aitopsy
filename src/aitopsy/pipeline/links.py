"""Ingest de-duplication helpers: inbox/import store mapping and adapter ``links()``.

``aitopsy import-export`` registers an ``export-*`` store whose archive is staged in
``inbox/``; a later scan of ``inbox/`` maps that path back onto the registered store id
instead of registering it twice. Adapter ``links()`` (native-id edges) are resolved to
canonical conversation ids. Explicit ``wrapper`` links are first handed to normalization
(``RawConversation.links``) so the wrapper collapses onto the chat it wraps even when its
text drifted. A link left un-collapsed (e.g. refused across compartments, or resolved
late across normalization chunks) marks the wrapper as a lineage duplicate only with
*proof*: both chats come from first-party local stores (never an export or a third-party
plugin, whose links are untrusted), share a privacy lane and a workspace -- the same
compartment, or a wrapper of unknown provenance pointing at a named chat; never two named
workspaces, never a named wrapper in favour of an unknown chat -- and the wrapper's turns
equal, or are a strict prefix of, the wrapped chat's
(:func:`~aitopsy.evidence.lineage_proof.turn_fingerprint`). Otherwise the link is kept as
an edge and both chats stay in the denominator (cycles are rejected at freeze). Links are
resolved by native ids only, never by prompt text.
"""

from __future__ import annotations

import dataclasses
import sqlite3
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from aitopsy.errors import AitopsyError
from aitopsy.evidence.lineage_links import is_unknown, may_join
from aitopsy.evidence.lineage_proof import turn_fingerprint

DECODE_ERRORS = (AitopsyError, OSError, sqlite3.Error, ValueError, KeyError, TypeError)


def registered_imports(conn: sqlite3.Connection) -> dict[str, str]:
    """Resolved root path -> store id of ``import-export`` registrations."""
    out: dict[str, str] = {}
    for store_id, root in conn.execute(
        "SELECT store_id, root_path FROM source_stores WHERE kind = 'web_export' "
        "AND store_id LIKE 'export-%'"
    ):
        try:
            out[str(Path(root).resolve())] = store_id
        except (OSError, ValueError):
            continue
    return out


def dedupe_candidates(candidates: Sequence[Any], imports: dict[str, str]) -> list[Any]:
    """Map inbox candidates onto their registered import store; drop duplicate stores."""
    seen: set[tuple[str, str]] = set()
    ids: set[str] = set()
    out = []
    for cand in candidates:
        try:
            path = Path(cand.path).resolve()
        except (OSError, ValueError):
            path = Path(cand.path)
        for root, store_id in imports.items():
            if str(path) == root or Path(root) in path.parents or path in Path(root).parents:
                cand = dataclasses.replace(cand, store_id=store_id)
                break
        key = (cand.adapter_id, str(path))
        if key in seen or cand.store_id in ids:
            continue
        seen.add(key)
        ids.add(cand.store_id)
        out.append(cand)
    return out


def collect_links(adapter: Any, snap: Any, result: Any) -> list[tuple[str, str, str]]:
    link_fn = getattr(adapter, "links", None)
    if not callable(link_fn):
        return []
    try:
        raw = list(link_fn(snap) or [])
    except DECODE_ERRORS as exc:
        result.issues.append({"code": "links_failed", "message": f"{type(exc).__name__}"[:120]})
        return []
    return [(str(e.get("src_native_id")), str(e.get("dst_native_id")), str(e.get("kind")))
            for e in raw if isinstance(e, Mapping)]


def resolve_links(
    result: Any, raw_links: list[tuple[str, str, str]], refs: dict[str, dict[str, Any]],
    batch: Any,
) -> list[tuple[str, str, str]]:
    """Native-id links -> canonical conv-id edges; wrapper edges mark lineage duplicates.

    A link whose two raw chats already collapsed into one canonical session is counted
    in ``result.collapsed_links`` (normalization persisted its ``wrapper`` edge).
    """
    alias = {s: c.conv_id for c in batch.conversations for s in (c.conv_id, *c.source_conv_ids)}
    superseded = set(result.link_duplicates)
    by_native: dict[str, str] = {}
    for conv_id, ref in sorted(
        refs.items(), key=lambda kv: (1 if kv[0] in superseded else 0, kv[0])
    ):
        if conv_id in alias:
            by_native.setdefault(str(ref["native_id"]), conv_id)
    dups = {c.conv_id for c in batch.conversations if c.duplicate is not None}
    convs = {c.conv_id: c for c in batch.conversations}
    edges: list[tuple[str, str, str]] = []
    for src_native, dst_native, kind in raw_links:
        raw_src, raw_dst = by_native.get(src_native), by_native.get(dst_native)
        if raw_src is None or raw_dst is None or raw_src == raw_dst:
            continue
        src, dst = alias[raw_src], alias[raw_dst]
        if src == dst:
            result.collapsed_links += 1
            continue
        edges.append((src, dst, kind))
        if kind == "wrapper" and src not in dups and dst not in dups and (
            result.link_duplicates.get(dst) != src
        ) and all(may_join(str(refs[r].get("harness") or "")) for r in (raw_src, raw_dst)) and (
            _proven_copy(convs.get(src), convs.get(dst))
        ):
            result.link_duplicates.setdefault(src, dst)
    return edges


def _turns(conv: Any) -> tuple[str, ...]:
    return tuple(
        turn_fingerprint(e.author, e.kind, e.text, e.blocks[0].meta if e.blocks else None)
        for e in conv.events
    )


def _same_workspace(src: Any, dst: Any) -> bool:
    """One workspace, or an unknown-provenance wrapper of a named chat (never cross-named)."""
    a, b = src.label.project_id, dst.label.project_id
    return a == b or (is_unknown(a) and not is_unknown(b))


def _proven_copy(src: Any, dst: Any) -> bool:
    """The wrapper adds nothing: same lane and workspace, its turns equal or prefix dst's."""
    if src is None or dst is None or src.label.lane is not dst.label.lane:
        return False
    if not _same_workspace(src, dst):
        return False
    a, b = _turns(src), _turns(dst)
    return bool(a) and len(a) <= len(b) and b[: len(a)] == a


__all__ = ["DECODE_ERRORS", "collect_links", "dedupe_candidates", "registered_imports",
           "resolve_links"]
