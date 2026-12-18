"""Carry an older profile's withdrawals into a fresh planned profile.

Engine behind ``aitopsy carry-withdrawals``. The older side is read through
:mod:`aitopsy.board.carry_source` (sealed, allowlisted, identifiers and hashes only). The
target must be a fresh planned collection of this build: every run ``PLANNED``/``FROZEN``,
nothing claimed, mapped, delivered, applied, reported or curated (:func:`check_target`).

Matching is identity-first and never textual:

* an older conversation is *linked* to a target conversation only when they share a strict
  identity key (:func:`aitopsy.board.carry_source.identity_keys`): the exact conversation
  id, its session root without ``~<12 hex>`` derived-identity suffixes, or an adapter plus
  the SHA-256 of a native chat id (including recorded members and the UUID views below);
* a whole-conversation block becomes a whole block on every linked conversation;
* a turn range (and every verified SpanRef of a withdrawn decision or artifact, including
  memory maps) is anchored by exact event hashes: the same turns at the same indices, else
  the unique exact occurrence, else the occurrence a unique exact context window selects,
  else every exact occurrence. When a covered older turn has no hash or no exact
  occurrence in a linked chat, that chat is withheld whole (a *conservative* block);
* an older conversation linked to more than one target conversation is *ambiguous*: its
  whole blocks become conservative blocks on each.

Writes are additive and idempotent: one ``BEGIN IMMEDIATE`` transaction of
:func:`aitopsy.board.suppressions.record_evidence` rows, nothing else. Blocks carry the
older row's reason and a fixed cohort (:data:`COHORT` or :data:`CONSERVATIVE_COHORT`). The
report is a closed set of integer counters (:data:`COUNTERS`), never an id or a value.
"""

from __future__ import annotations

import contextlib
import json
import re
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.board import suppressions as sup
from aitopsy.board.carry_source import (
    MAX_TURN,
    CarryError,
    OldRange,
    SealedBoard,
    SourceWithdrawals,
    identity_keys,
    native_hash,
    preflight,
)
from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import load_migrations
from aitopsy.errors import AitopsyError, BoardBusyError

SCHEMA = "aitopsy.carry-withdrawals.v1"
COHORT = "carry-withdrawals"
CONSERVATIVE_COHORT = "carry-withdrawals:conservative"
MAX_CONTEXT = 64
FRESH_RUN_STATES = ("PLANNED", "FROZEN")
WORK_LEDGER_STATES = ("LEASED", "RETRY_PENDING", "MAPPED_SIGNAL", "MAPPED_NO_SIGNAL",
                      "QUARANTINED")
# Any row here means a worker, compile, delivery, apply, report or curation step ran.
WORK_TABLES = (
    "candidates", "decision_records", "project_folds", "open_mysteries", "artifacts",
    "artifact_evidence", "artifact_suppressions", "sink_outbox", "sink_receipts",
    "sync_cursors", "decision_outcomes", "outbox_successors", "map_unit_receipts",
    "map_candidate_omissions", "map_turn_omissions", "evidence_restrictions",
    "outbox_privacy_retracts",
    "episode_annotations", "false_neg_audit",
    "liveness_checks", "liveness_retractions", "interventions", "intervention_observations",
    "agent_feedback", "canonical_docs", "utilization_proposals", "friction_events",
    "telemetry_metrics", "run_store_deltas", "source_chat_members",
)  # fmt: skip
TARGET_SQL: dict[str, str] = {
    "migrations": "SELECT version, checksum FROM schema_migrations ORDER BY version",
    "tables": "SELECT name FROM sqlite_master WHERE type = 'table'",
    "runs": "SELECT status, tokens_spent, cost_spent_usd FROM runs",
    "packs": "SELECT COUNT(*) FROM work_packs WHERE state <> 'PENDING' OR attempts <> 0 "
             "OR lease_token IS NOT NULL OR lease_owner IS NOT NULL "
             "OR submit_hash IS NOT NULL",
    "chats": "SELECT COUNT(*) FROM chat_ledger WHERE state IN (SELECT value FROM json_each(?))",
    "segments": "SELECT COUNT(*) FROM segment_ledger WHERE knowledge_verdict IS NOT NULL "
                "OR state IN (SELECT value FROM json_each(?))",
    "conversations": "SELECT c.conv_id, c.native_id, s.adapter_id FROM conversations c "
                     "LEFT JOIN source_stores s ON s.store_id = c.store_id",
    "joined": "SELECT c.conv_id, m.value FROM conversations c, "
              "json_each(c.metadata_json, '$.source_conv_ids') m WHERE m.type='text'",
    "events": "SELECT turn_index, text_hash FROM events WHERE conv_id = ? ORDER BY turn_index",
    "existing": "SELECT 1 FROM evidence_suppressions WHERE conv_id = ? AND turn_start = ? "
                "AND turn_end = ?",
}  # fmt: skip
COUNTERS: dict[str, tuple[str, ...]] = {
    "source": ("evidence_blocks", "whole_blocks", "range_blocks", "tombstones",
               "decision_tombstones", "artifact_tombstones", "map_tombstones",
               "tombstone_refs", "conversations"),
    "matched": ("conversations", "whole_blocks", "ranges", "ranges_exact", "ranges_moved",
                "ranges_repeated", "ranges_withheld", "ranges_unanchored", "tombstones"),
    "absent": ("conversations", "whole_blocks", "ranges", "tombstones"),
    "ambiguous": ("conversations",),
    "unresolved": ("tombstones_without_refs", "digest_only", "tombstones_partial",
                   "unusable_refs", "unusable_rows"),
    "target": ("conversations", "whole_blocks", "range_blocks", "conservative_blocks",
               "planned", "existing", "additions", "added"),
}
NEXT_PREVIEW = ("Preview only: nothing was written. Review absent, ambiguous and unresolved "
                "counters, then rerun with --commit and an explicit --state-dir before any "
                "`aitopsy work claim`.")
NEXT_NOOP = ("Nothing to add: the target already holds every block this older profile maps "
             "to. Review absent, ambiguous and unresolved counters before any "
             "`aitopsy work claim`.")
NEXT_COMMIT = ("Recorded. Run the same command without --commit: it must report additions 0 "
               "before any `aitopsy work claim`.")
NEXT_TEXTS = (NEXT_PREVIEW, NEXT_NOOP, NEXT_COMMIT)


# -- target gate ----------------------------------------------------------------------
def check_target(conn: sqlite3.Connection) -> None:
    """Refuse anything but a fresh collection planned by this build (raises CarryError)."""
    try:
        tables = {str(r[0]) for r in conn.execute(TARGET_SQL["tables"])}
        if "schema_migrations" not in tables:
            raise CarryError("carry_target_unsupported")
        applied = [(int(v), str(c)) for v, c in conn.execute(TARGET_SQL["migrations"])]
        if applied != [(m.version, m.checksum) for m in load_migrations()]:
            raise CarryError("carry_target_unsupported")
        runs = conn.execute(TARGET_SQL["runs"]).fetchall()
        if not runs or any(str(status) not in FRESH_RUN_STATES or tokens or cost
                           for status, tokens, cost in runs):
            raise CarryError("carry_target_not_fresh")
        states = json.dumps(WORK_LEDGER_STATES)
        busy = (conn.execute(TARGET_SQL["packs"]).fetchone()[0]
                or conn.execute(TARGET_SQL["chats"], (states,)).fetchone()[0]
                or conn.execute(TARGET_SQL["segments"], (states,)).fetchone()[0])
        if busy:
            raise CarryError("carry_target_not_fresh")
        for table in WORK_TABLES:
            if table in tables and conn.execute(
                f'SELECT EXISTS (SELECT 1 FROM "{table}")'  # table names are WORK_TABLES only
            ).fetchone()[0]:
                raise CarryError("carry_target_not_fresh")
    except sqlite3.Error as exc:
        raise CarryError("carry_target_unreadable") from exc


# -- target identities and turn hashes ------------------------------------------------
_ADAPTER_VIEWS = {"codex": ("", "history:", "thread:"), "claude_code": ("", "history:")}
_SESSION_UUID = re.compile(r"[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12}")


def _session_views(adapter: str | None, native: Any) -> list[tuple[str, str]]:
    """Derive hashes on the new side only. A title, text, or child id is never a key."""
    if adapter not in _ADAPTER_VIEWS or not isinstance(native, str):
        return []
    prefixes = _ADAPTER_VIEWS[adapter]
    for prefix in prefixes:
        if native.startswith(prefix) and _SESSION_UUID.fullmatch(uid := native[len(prefix):]):
            return [(adapter, native_hash(p + uid)) for p in prefixes if p != prefix]
    return []


@dataclass(slots=True)
class TargetView:
    """Identity keys of every target conversation, plus lazily loaded turn hashes."""

    conn: sqlite3.Connection
    keys: dict[str, set[str]] = field(default_factory=lambda: defaultdict(set))
    _turns: dict[str, tuple[list[str | None], dict[str, list[int]]]] = field(
        default_factory=dict)

    @classmethod
    def load(cls, conn: sqlite3.Connection) -> TargetView:
        view = cls(conn)
        for conv_id, native_id, adapter in conn.execute(TARGET_SQL["conversations"]):
            conv = str(conv_id)
            nhash = native_hash(native_id) if isinstance(native_id, str) and native_id else None
            adapter_id = adapter if isinstance(adapter, str) and adapter else None
            aliases = _session_views(adapter_id, native_id)
            for key in identity_keys(conv, adapter_id, nhash, aliases):
                view.keys[key].add(conv)
        # A full plan stores the exact inputs of a joined session on its surviving row.
        # Its incremental membership table is still empty at the time of the transfer.
        for conv_id, member in conn.execute(TARGET_SQL["joined"]):
            if member != conv_id and re.fullmatch(r"[a-z0-9_]+-[0-9a-f]{16}", member):
                for key in identity_keys(member):
                    view.keys[key].add(str(conv_id))
        return view

    def lookup(self, keys: Iterable[str]) -> list[str]:
        return sorted({conv for key in keys for conv in self.keys.get(key, ())})

    def turns(self, conv_id: str) -> tuple[list[str | None], dict[str, list[int]]]:
        cached = self._turns.get(conv_id)
        if cached is None:
            seq: list[str | None] = []
            for index, digest in self.conn.execute(TARGET_SQL["events"], (conv_id,)):
                if not isinstance(index, int) or not 0 <= index <= MAX_TURN:
                    continue
                if index >= len(seq):
                    seq.extend([None] * (index + 1 - len(seq)))
                seq[index] = str(digest) if isinstance(digest, str) else None
            positions: dict[str, list[int]] = defaultdict(list)
            for i, digest in enumerate(seq):
                if digest is not None:
                    positions[digest].append(i)
            cached = (seq, dict(positions))
            self._turns[conv_id] = cached
        return cached


# -- exact anchoring --------------------------------------------------------------------
def _occurrences(new: Sequence[str | None], positions: Mapping[str, list[int]],
                 window: Sequence[str], limit: int = 0) -> list[int]:
    width = len(window)
    hits: list[int] = []
    for p in positions.get(window[0], ()):
        if p + width <= len(new) and all(new[p + j] == window[j] for j in range(1, width)):
            hits.append(p)
            if limit and len(hits) >= limit:
                break
    return hits


def _window(old: Mapping[int, str], lo: int, hi: int) -> list[str] | None:
    """Older turn hashes ``lo..hi``; None as soon as one turn has no hash."""
    found: list[str] = []
    for index in range(lo, hi + 1):
        digest = old.get(index)
        if digest is None:
            return None
        found.append(digest)
    return found


def _disambiguate(old: Mapping[int, str], new: Sequence[str | None],
                  positions: Mapping[str, list[int]], start: int, end: int) -> int | None:
    """Position of the core selected by the smallest unique exact context, else None."""
    first, last = min(old), max(old)
    for k in range(1, MAX_CONTEXT + 1):
        lo, hi = max(first, start - k), min(last, end + k)
        variants = {(lo, hi), (lo, end), (start, hi)} - {(start, end)}
        picks: set[int] = set()
        repeated = False
        for a, b in sorted(variants):
            window = _window(old, a, b)
            if window is None:
                continue
            hits = _occurrences(new, positions, window, limit=2)
            if len(hits) == 1:
                picks.add(hits[0] + start - a)
            elif hits:
                repeated = True
        if len(picks) == 1:
            return picks.pop()
        if picks or not repeated or (lo == first and hi == last):
            return None
    return None


def anchor(old: Mapping[int, str], new: Sequence[str | None],
           positions: Mapping[str, list[int]], start: int, end: int
           ) -> list[tuple[int, int]] | None:
    """Target spans holding the exact older turns ``start..end`` (None: withhold the chat)."""
    core = _window(old, start, end)
    if core is None:
        return None
    width = end - start
    if end < len(new) and all(new[start + j] == core[j] for j in range(width + 1)):
        return [(start, end)]
    hits = _occurrences(new, positions, core)
    if not hits:
        return None
    if len(hits) > 1:
        chosen = _disambiguate(old, new, positions, start, end)
        if chosen is not None:
            hits = [chosen]
    return [(p, p + width) for p in hits]


# -- plan -------------------------------------------------------------------------------
@dataclass(slots=True)
class CarryPlan:
    blocks: dict[tuple[str, int, int], tuple[str, str]]  # (conv, start, end) -> (reason, cohort)
    counts: dict[str, Counter[str]]


def _carry_range(rng: OldRange, targets: Sequence[str], src: SourceWithdrawals,
                 view: TargetView, held: dict[str, set[str]],
                 spans: dict[str, dict[tuple[int, int], set[str]]], c: dict[str, Counter[str]]
                 ) -> None:
    if not targets:
        c["absent"]["ranges"] += 1
        return
    c["matched"]["ranges"] += 1
    old = src.turns.get(rng.conv_id, {})
    unanchored = _window(old, rng.start, rng.end) is None
    withheld = moved = repeated = False
    for target in targets:
        new, positions = view.turns(target)
        found = None if unanchored else anchor(old, new, positions, rng.start, rng.end)
        if found is None:
            held.setdefault(target, set()).add(rng.reason)
            withheld = True
            continue
        for span in found:
            spans.setdefault(target, {}).setdefault(span, set()).add(rng.reason)
        moved |= any(span != (rng.start, rng.end) for span in found)
        repeated |= len(found) > 1
    if withheld:
        c["matched"]["ranges_withheld"] += 1
        c["matched"]["ranges_unanchored"] += int(unanchored)
    else:
        c["matched"]["ranges_exact"] += 1
        c["matched"]["ranges_moved"] += int(moved)
        c["matched"]["ranges_repeated"] += int(repeated)


def build_plan(src: SourceWithdrawals, view: TargetView) -> CarryPlan:
    c: dict[str, Counter[str]] = {group: Counter() for group in COUNTERS}
    convs = src.conversations
    links = {conv: view.lookup(src.identities.get(conv) or identity_keys(conv))
             for conv in convs}
    whole: dict[str, set[str]] = {}
    held: dict[str, set[str]] = {}
    spans: dict[str, dict[tuple[int, int], set[str]]] = {}
    for blk in src.blocks:
        targets = links[blk.conv_id]
        if not blk.whole:
            _carry_range(blk, targets, src, view, held, spans, c)
        elif not targets:
            c["absent"]["whole_blocks"] += 1
        else:
            c["matched"]["whole_blocks"] += 1
            bucket = whole if len(targets) == 1 else held
            for target in targets:
                bucket.setdefault(target, set()).add(blk.reason)
    linked_refs: Counter[int] = Counter()
    for ref in src.refs:
        _carry_range(ref, links[ref.conv_id], src, view, held, spans, c)
        linked_refs[ref.tombstone] += int(bool(links[ref.conv_id]))
    for index, tomb in enumerate(src.tombstones):
        if tomb.refs == 0:
            c["unresolved"]["tombstones_without_refs"] += 1
            c["unresolved"]["digest_only"] += int(tomb.has_digest)
        elif linked_refs[index] == 0:
            c["absent"]["tombstones"] += 1
        elif linked_refs[index] == tomb.refs and not tomb.unusable_refs:
            c["matched"]["tombstones"] += 1
        else:
            c["unresolved"]["tombstones_partial"] += 1
    blocks: dict[tuple[str, int, int], tuple[str, str]] = {}
    for target, reasons in whole.items():
        blocks[(target, -1, -1)] = (min(reasons), COHORT)
    for target, reasons in held.items():
        blocks.setdefault((target, -1, -1), (min(reasons), CONSERVATIVE_COHORT))
    for target, by_span in spans.items():
        if target in whole or target in held:
            continue
        for (start, end), reasons in by_span.items():
            blocks[(target, start, end)] = (min(reasons), COHORT)
    s = c["source"]
    s["evidence_blocks"] = len(src.blocks)
    s["whole_blocks"] = sum(1 for b in src.blocks if b.whole)
    s["range_blocks"] = s["evidence_blocks"] - s["whole_blocks"]
    s["tombstones"] = len(src.tombstones)
    s["decision_tombstones"] = sum(1 for t in src.tombstones if t.kind == "decision")
    s["artifact_tombstones"] = s["tombstones"] - s["decision_tombstones"]
    s["map_tombstones"] = sum(1 for t in src.tombstones if t.memory_map)
    s["tombstone_refs"] = len(src.refs)
    s["conversations"] = len(convs)
    c["matched"]["conversations"] = sum(1 for conv in convs if links[conv])
    c["absent"]["conversations"] = sum(1 for conv in convs if not links[conv])
    c["ambiguous"]["conversations"] = sum(1 for conv in convs if len(links[conv]) > 1)
    c["unresolved"]["unusable_refs"] = sum(t.unusable_refs for t in src.tombstones)
    c["unresolved"]["unusable_rows"] = src.unusable_rows
    t = c["target"]
    t["conversations"] = len({key[0] for key in blocks})
    t["whole_blocks"] = len(whole)
    t["conservative_blocks"] = sum(1 for target in held if target not in whole)
    t["range_blocks"] = sum(1 for key in blocks if key[1] != -1)
    t["planned"] = len(blocks)
    return CarryPlan(blocks, c)


def _existing(conn: sqlite3.Connection, plan: CarryPlan) -> int:
    return sum(1 for key in plan.blocks
               if conn.execute(TARGET_SQL["existing"], key).fetchone() is not None)


def report(plan: CarryPlan, *, existing: int, added: int, dry_run: bool) -> dict[str, Any]:
    """The closed output contract: booleans, integer counters and one fixed text."""
    plan.counts["target"]["existing"] = existing
    plan.counts["target"]["additions"] = plan.counts["target"]["planned"] - existing
    plan.counts["target"]["added"] = added
    out: dict[str, Any] = {"schema": SCHEMA, "dry_run": dry_run, "commit": not dry_run}
    for group, names in COUNTERS.items():
        out[group] = {name: int(plan.counts[group][name]) for name in names}
    unresolved = out["unresolved"]
    out["review"] = (out["absent"]["conversations"] + out["ambiguous"]["conversations"]
                     + unresolved["tombstones_without_refs"] + unresolved["tombstones_partial"]
                     + unresolved["unusable_refs"] + unresolved["unusable_rows"])
    if not dry_run:
        out["next"] = NEXT_COMMIT
    else:
        out["next"] = NEXT_PREVIEW if out["target"]["additions"] else NEXT_NOOP
    return out


# -- preview / commit -------------------------------------------------------------------
def preview(src: SourceWithdrawals, board: Path) -> dict[str, Any]:
    """Plan against a sealed, immutable view of the target: writes nothing anywhere."""
    sealed = SealedBoard.open(board, role="target")
    try:
        try:
            check_target(sealed.conn)
            plan = build_plan(src, TargetView.load(sealed.conn))
            existing = _existing(sealed.conn, plan)
        except sqlite3.Error as exc:
            raise CarryError("carry_target_unreadable") from exc
        sealed.verify_unchanged()
    finally:
        sealed.close()
    return report(plan, existing=existing, added=0, dry_run=True)


def commit(src: SourceWithdrawals, board: Path) -> dict[str, Any]:
    """Re-check and record the plan in one writer transaction (all or nothing)."""
    real, _ = preflight(board, "target")
    try:
        conn = connect(real)
    except (AitopsyError, sqlite3.Error) as exc:
        raise CarryError("carry_target_busy") from exc
    try:
        with immediate(conn):
            check_target(conn)
            plan = build_plan(src, TargetView.load(conn))
            existing = _existing(conn, plan)
            added = 0
            for (conv_id, start, end), (reason, cohort) in sorted(plan.blocks.items()):
                added += int(sup.record_evidence(conn, conv_id, start, end, reason=reason,
                                                 cohort=cohort))
    except BoardBusyError as exc:
        raise CarryError("carry_target_busy") from exc
    finally:
        with contextlib.suppress(sqlite3.Error):
            conn.close()
    return report(plan, existing=existing, added=added, dry_run=False)


__all__ = [
    "COHORT",
    "CONSERVATIVE_COHORT",
    "COUNTERS",
    "NEXT_TEXTS",
    "SCHEMA",
    "TARGET_SQL",
    "WORK_TABLES",
    "CarryPlan",
    "TargetView",
    "anchor",
    "build_plan",
    "check_target",
    "commit",
    "preview",
    "report",
]
