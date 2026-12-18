"""Rebuild Tier-0 :class:`Session` objects from the blackboard + evidence projection.

Unlike a text-only rebuild, this restores each event's tool envelope (``tool``,
``command``, ``path``, ``approval``, ``exit_code``, ``compaction``) and typed status
(``is_error``, ``tool_status``, hidden/truncated flags, call ids) from ``events.meta_json``
onto the first content block, and enriches episodes with the Tier-1
``episode_annotations`` (``task_class``) so detectors see the same signals the live
harness produced. Missing columns (older boards) degrade gracefully.

Withdrawn evidence never reaches a detector: a wholly suppressed or restricted
conversation is skipped (the shared :class:`~aitopsy.mcp.guard.EvidenceGuard`), and of the
rest only the turns :func:`prove_turns` keeps are analysed: never a withdrawn turn (a range,
a turn a suppressed decision or artifact cites, a block carried from a proven copy), a
verbatim echo of withdrawn words, or a turn whose projected row is not the board's event
there (:func:`aitopsy.evidence.projection_identity.matches`). Every Stage-0 episode and
Tier-1 annotation that includes such a turn is dropped with it, so no intent, outcome or
task class built on it survives; other turns keep their true numbers, and a chat is left out
only when none of its turns can be proven. Board and projection are each read through one
snapshot. Without a run, proven copies (``duplicate`` metadata) are skipped as well. Kept
forks get their ``copy_chain`` (see :class:`~aitopsy.utilization.features.Session`).
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from aitopsy.board.suppressions import WHOLE_CONVERSATION
from aitopsy.domain.evidence import (
    AuthorKind,
    CanonicalEvent,
    ContentBlock,
    Episode,
    EpisodeOutcome,
    MessageKind,
)
from aitopsy.evidence import projection_identity as identity
from aitopsy.evidence.provenance import normalize_workspace_path
from aitopsy.paths import workspace_path
from aitopsy.utilization.features import Session

META_KEYS = ("tool", "command", "path", "approval", "exit_code", "compaction")
# Typed status (G/H ``events.meta_json`` contract): booleans stay booleans, ids stay ids.
STATUS_FLAGS = ("is_error", "truncated", "hidden", "thinking", "ambiguous", "unparseable")
STATUS_KEYS = ("tool_use_id", "call_id", "tool_call_id", "tool_status")
_EXCLUDED_STATES = ("EXCLUDED_DUPLICATE_LINEAGE", "EXCLUDED_DUPLICATE_PREFIX", "EXCLUDED_USER")


def _columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {str(r[1]) for r in conn.execute(f"PRAGMA table_info({table})")}


def _has_table(conn: sqlite3.Connection, table: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)
    ).fetchone()
    return row is not None


def event_meta(raw: str | None) -> dict[str, Any]:
    """Whitelisted tool envelope from ``meta_json`` (unknown keys are dropped)."""
    if not raw:
        return {}
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    meta: dict[str, Any] = {}
    for key in META_KEYS:
        value = data.get(key)
        if value is None:
            continue
        if key == "exit_code":
            if isinstance(value, bool):
                continue  # a boolean is never an exit status
            try:
                meta[key] = int(value)
            except (TypeError, ValueError):
                continue
        elif key == "compaction":
            meta[key] = bool(value)
        else:
            meta[key] = str(value)
    for key in STATUS_FLAGS:
        if isinstance(data.get(key), bool):
            meta[key] = data[key]
    for key in STATUS_KEYS:
        value = data.get(key)
        if isinstance(value, str) and 0 < len(value) <= 128:
            meta[key] = value
    return meta


@dataclass(frozen=True, slots=True)
class TurnProof:
    """Which board turns of one conversation session analysis may use.

    ``texts`` maps every usable turn to its proven projected text (empty when no projection
    was read: board metadata only); ``withheld`` holds every turn nothing may be taken from.
    """

    texts: Mapping[int, str]
    withheld: frozenset[int]
    whole: bool = False  # the conversation itself is withdrawn

    def usable(self, turn: int) -> bool:
        return int(turn) not in self.withheld

    def touches(self, start: Any, end: Any) -> bool:
        """``[start, end]`` includes a withheld turn (so whatever was built on it is unusable)."""
        try:
            lo, hi = int(start), int(end)
        except (TypeError, ValueError):
            return True
        return any(lo <= t <= hi for t in self.withheld)


def prove_turns(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, conv_id: str,
    events: Sequence[Any], guard: Any,
) -> TurnProof:
    """Bind one conversation's board ``events`` to its projection and current withdrawals.

    A turn is withheld when the current withdrawal covers it
    (:func:`aitopsy.pipeline.withdrawal.for_conversation`, and the ``guard``'s
    :class:`~aitopsy.board.suppressions.SuppressionIndex`), when it repeats withdrawn words
    (the Map echo rule), or -- with ``proj`` -- when no projected row at its position is the
    board's event (same id and recorded full-text digest). A withdrawn turn whose own text
    cannot be proven leaves no echo ruled out, so then every turn with text is withheld.
    Without ``proj`` only withdrawals apply and no text is proven (board metadata only).
    """
    from aitopsy.pipeline import withdrawal  # pipeline imports utilization

    turns = [int(e["turn_index"]) for e in events]
    w = withdrawal.for_conversation(conn, conv_id)
    whole = w.whole or any(a == WHOLE_CONVERSATION for a, _ in guard.index.ranges.get(conv_id, ()))
    if whole:
        return TurnProof({}, frozenset(turns), True)
    held = {t for t in turns if w.covers(t) or guard.turns_blocked(conv_id, t, t)}
    if proj is None:
        return TurnProof({}, frozenset(held))
    projected = {int(r[0]): (r[1], str(r[2])) for r in proj.execute(
        "SELECT turn_index, event_id, text FROM projection_turns WHERE conv_id = ?",
        (conv_id,))}
    proven: dict[int, str] = {}
    for event in events:
        row = projected.get(int(event["turn_index"]))
        if row is not None and identity.matches(event, row[0], row[1]):
            proven[int(event["turn_index"])] = row[1]
    held |= set(turns) - set(proven)
    spans = [s for s in w.spans() if s[0] >= 0] if not (w.empty or w.whole) else []
    sources = sorted(t for t in {*turns, *projected} if any(a <= t <= b for a, b in spans))
    if any(t not in proven for t in sources):  # withdrawn text unknown: no echo ruled out
        held |= {t for t, text in proven.items() if text.strip()}
    elif sources:
        # Analysis reads every kind of turn, so every turn with text is checked for echoes,
        # including the reasoning and injected rows no worker is shown.
        rows = [(t, "assistant", text, "text") for t, text in sorted(proven.items())
                if t not in held]
        echo = withdrawal.withheld_turns(
            conn, proj, conv_id, rows, withdrawal=w,
            revision=identity.text_key((t, projected[t][0], proven[t]) for t in sources))
        held |= echo.turns
    return TurnProof({t: x for t, x in proven.items() if t not in held}, frozenset(held))


def annotations_by_conv(
    conn: sqlite3.Connection, run_id: str | None = None
) -> dict[str, list[dict[str, Any]]]:
    if not _has_table(conn, "episode_annotations"):
        return {}
    sql = "SELECT * FROM episode_annotations"
    params: tuple[Any, ...] = ()
    if run_id is not None:
        sql += " WHERE run_id = ?"
        params = (run_id,)
    out: dict[str, list[dict[str, Any]]] = {}
    for row in conn.execute(sql + " ORDER BY conv_id, turn_start, segment_idx", params):
        out.setdefault(str(row["conv_id"]), []).append(dict(row))
    return out


def _episodes(
    conn: sqlite3.Connection, conv_id: str, notes: list[dict[str, Any]],
    touches: Callable[[Any, Any], bool] | None = None,
) -> tuple[Episode, ...]:
    """Stage-0 episodes (else ``notes`` as episodes); ``touches`` drops those it rejects."""
    def task_for(start: int, end: int) -> str | None:
        hit = next((n for n in notes if n["turn_start"] <= end and start <= n["turn_end"]), None)
        return None if hit is None else hit.get("task_class")

    rows = conn.execute(
        "SELECT * FROM episodes WHERE conv_id = ? ORDER BY turn_start, episode_id", (conv_id,)
    ).fetchall()
    episodes = [
        Episode(
            str(ep["episode_id"]), conv_id, int(ep["turn_start"]), int(ep["turn_end"]),
            str(ep["intent"]), EpisodeOutcome(ep["outcome"]),
            ep["task_class"] or task_for(int(ep["turn_start"]), int(ep["turn_end"])),
        )
        for ep in rows if touches is None or not touches(ep["turn_start"], ep["turn_end"])
    ]  # fmt: skip
    if not rows:
        episodes = [
            Episode(
                f"{conv_id}:a{n['segment_idx']}:{n['turn_start']}", conv_id,
                int(n["turn_start"]), int(n["turn_end"]), str(n["intent"]),
                EpisodeOutcome(n["outcome"]), n.get("task_class"),
            )
            for n in notes
        ]  # fmt: skip
    return tuple(episodes)


def _dir_candidate(raw: Any, *, allow_file_parent: bool = False) -> Path | None:
    from aitopsy.mcp.guard import local_workspace

    if not isinstance(raw, str) or not local_workspace(raw) or "\x00" in raw:
        return None
    for text in (raw.strip(), normalize_workspace_path(raw) or ""):
        if not text:
            continue
        cand = workspace_path(text).expanduser()
        if not cand.is_absolute():
            continue
        if cand.is_dir():
            return cand
        if allow_file_parent and cand.is_file():
            return cand.parent
    return None


def workspace_dirs(conn: sqlite3.Connection, *, matcher: Any = None) -> list[Path]:
    """Valid existing local directory paths recorded per conversation/store.

    Restricted workspaces (:mod:`aitopsy.policy.restricted`: path tokens, linked
    worktrees, git remotes) are never returned, so no rule/skill/config file inside one
    is ever read by a utilization pass. ``matcher`` carries the operator's own terms
    (``matcher_for(config)``); without it only the built-in floor applies. Each distinct
    recorded value is resolved and judged once, however many conversations share it.
    """
    from aitopsy.mcp.guard import conversation_sources, metadata_workspaces, trusted_store
    from aitopsy.policy.restricted import default_matcher

    matcher = matcher if matcher is not None else default_matcher()
    dirs: list[Path] = []
    seen: set[Path] = set()
    tried: set[tuple[str, bool]] = set()

    def add(raw: Any, *, allow_file_parent: bool = False) -> None:
        if not isinstance(raw, str) or (raw, allow_file_parent) in tried:
            return
        tried.add((raw, allow_file_parent))
        if matcher.match_path(raw):
            return
        path = _dir_candidate(raw, allow_file_parent=allow_file_parent)
        if path is None or matcher.workspace_reason(str(path)) is not None:
            return
        resolved = path.resolve()
        if resolved not in seen:
            seen.add(resolved)
            dirs.append(path)

    for _, key, raw, trusted in conversation_sources(conn):
        if not trusted or (key and matcher.match_key(key)):
            continue
        spaces = metadata_workspaces(raw)
        if spaces is None:
            continue
        for space in spaces:
            add(space)
        meta = _meta_dict(raw)
        add(meta.get("root"))
        add(meta.get("root_path"))
        add(key)
    if _has_table(conn, "source_stores"):
        store_cols = _columns(conn, "source_stores")
        if not {"adapter_id", "root_path"} <= store_cols:
            return dirs
        sql = "SELECT DISTINCT adapter_id, root_path FROM source_stores WHERE root_path IS NOT NULL"
        if "included" in store_cols:
            sql += " AND included = 1"
        for adapter, raw in conn.execute(sql):
            if trusted_store(adapter):
                add(raw, allow_file_parent=True)
    return dirs


def scan_roots(paths: Any, matcher: Any = None) -> list[Path]:
    """``paths`` in order, de-duplicated, without any restricted workspace.

    The one gate before a utilization pass reads instruction, skill, MCP or plugin files:
    a directory the operator restricted (``matcher_for(config)``: path tokens, linked
    worktree, git remote) is never handed to a scanner. Each distinct path is judged once.
    """
    from aitopsy.policy.restricted import default_matcher

    matcher = matcher if matcher is not None else default_matcher()
    kept: list[Path] = []
    judged: dict[Path, bool] = {}
    for raw in paths:
        path = Path(raw).expanduser()
        if path not in judged:
            try:
                judged[path] = matcher.workspace_reason(str(path)) is None
            except (OSError, ValueError, RuntimeError):
                judged[path] = False  # an unknowable workspace identity is never scanned
            if judged[path]:
                kept.append(path)
    return kept


def _meta_dict(raw: Any) -> dict[str, Any]:
    try:
        data = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _lineage(meta: dict[str, Any]) -> tuple[str, int] | None:
    raw = meta.get("lineage")
    if not isinstance(raw, dict):
        return None
    owner, shared = raw.get("of"), raw.get("shared_turns")
    if not isinstance(owner, str) or not owner or isinstance(shared, bool):
        return None
    return (owner, shared) if isinstance(shared, int) and shared > 0 else None


def _copied_turns(fork: Session, owner: Session, shared: int) -> int:
    """Leading shared turns that are the *very same* events (same time, or no time at all)."""
    mine = {e.turn_index: e for e in fork.events}
    theirs = {e.turn_index: e for e in owner.events}
    copied = 0
    for turn in range(shared):
        a, b = mine.get(turn), theirs.get(turn)
        if a is not None and b is not None and (a.ts != b.ts or a.author is not b.author):
            break  # a genuine repeat at another time is independent evidence
        copied = turn + 1
    return copied


def _attach_lineage(sessions: list[Session], links: dict[str, tuple[str, int]]) -> list[Session]:
    by_id = {s.conv_id: s for s in sessions}
    direct: dict[str, tuple[str, int]] = {}
    for conv_id, (owner, shared) in links.items():
        if owner in by_id and owner != conv_id and conv_id in by_id:
            copied = _copied_turns(by_id[conv_id], by_id[owner], shared)
            if copied:
                direct[conv_id] = (owner, copied)
    out = []
    for session in sessions:
        chain: list[tuple[str, int]] = []
        seen = {session.conv_id}
        cur, limit = session.conv_id, None
        while cur in direct and len(chain) < 16:
            owner, copied = direct[cur]
            if owner in seen:
                break
            limit = copied if limit is None else min(limit, copied)
            chain.append((owner, limit))
            seen.add(owner)
            cur = owner
        out.append(dataclasses.replace(session, copy_chain=tuple(chain)) if chain else session)
    return out


def load_board_sessions(
    conn: sqlite3.Connection, proj: sqlite3.Connection, *, run_id: str | None = None,
    config: Any = None,
) -> list[Session]:
    """Every non-excluded, non-withdrawn conversation as a metadata-rich :class:`Session`.

    Only proven, non-withheld turns (:func:`prove_turns`) are analysed, with their true turn
    numbers; episodes and annotations that include a withheld turn are dropped. The board and
    the projection are each read through one snapshot.
    """
    from aitopsy.mcp.guard import EvidenceGuard

    if not conn.in_transaction:
        # Withdrawals carried onto proven copies are cached per connection only outside a
        # transaction: fill that cache once before the snapshot, not once per conversation.
        EvidenceGuard.load(conn, config, "")
    with identity.board_snapshot(conn), identity.board_snapshot(proj):
        return _load_sessions(conn, proj, run_id, config)


def _load_sessions(
    conn: sqlite3.Connection, proj: sqlite3.Connection, run_id: str | None, config: Any,
) -> list[Session]:
    from aitopsy.mcp.guard import EvidenceGuard

    guard = EvidenceGuard.load(conn, config, "")
    conv_cols = _columns(conn, "conversations")
    extra = [c for c in ("harness", "model", "started_at", "metadata_json") if c in conv_cols]
    select = ", ".join(["c.conv_id", "c.project_key", *(f"c.{c}" for c in extra)])
    sql = f"SELECT {select} FROM conversations c"
    params: tuple[Any, ...] = ()
    if run_id is not None:
        marks = ", ".join("?" for _ in _EXCLUDED_STATES)
        sql += (
            " JOIN chat_ledger l ON l.conv_id = c.conv_id AND l.run_id = ? "
            f"WHERE l.state NOT IN ({marks})"
        )
        params = (run_id, *_EXCLUDED_STATES)
    has_meta = "meta_json" in _columns(conn, "events")
    notes = annotations_by_conv(conn, run_id)
    sessions: list[Session] = []
    links: dict[str, tuple[str, int]] = {}
    restricted: dict[str, bool] = {}  # one judgement per distinct workspace

    def shown_workspace(path: Path | None) -> str | None:
        if path is None:
            return None
        text = str(path)
        if text not in restricted:
            restricted[text] = guard.matcher.workspace_reason(text, check_git=False) is not None
        return None if restricted[text] else text

    for conv in conn.execute(sql + " ORDER BY c.conv_id", params).fetchall():
        conv_id = str(conv["conv_id"])
        meta = _meta_dict(conv["metadata_json"]) if "metadata_json" in extra else {}
        if run_id is None and isinstance(meta.get("duplicate"), dict):
            continue  # a proven copy is never a second occurrence
        if guard.conversation_blocked(conn, conv_id) or (
            conv["project_key"] and guard.matcher.match_key(str(conv["project_key"]))
        ):
            continue  # suppressed or restricted: never analysed, never proposed
        rows = conn.execute(
            "SELECT * FROM events WHERE conv_id = ? ORDER BY turn_index", (conv_id,)
        ).fetchall()
        proof = prove_turns(conn, proj, conv_id, rows, guard)
        events = []
        for e in rows:
            turn = int(e["turn_index"])
            if turn not in proof.texts:
                continue  # withdrawn, an echo of withdrawn words, or not the board's event
            kind = MessageKind(e["message_kind"])
            meta_ev = event_meta(e["meta_json"]) if has_meta else {}
            block = ContentBlock(kind, proof.texts[turn], meta=meta_ev)
            events.append(
                CanonicalEvent(
                    str(e["event_id"]), conv_id, turn, AuthorKind(e["author_kind"]), kind,
                    (block,), e["ts"],
                )
            )  # fmt: skip
        if not events:
            continue
        conv_notes = [n for n in notes.get(conv_id, [])
                      if not proof.touches(n["turn_start"], n["turn_end"])]
        classes = [n.get("task_class") for n in conv_notes if n.get("task_class")]
        lineage = _lineage(meta)
        if lineage is not None:
            links[conv_id] = lineage
        workspace = (_dir_candidate(meta.get("workspace_dir"))
                     if guard.trusted_conversation(conn, conv_id) else None)
        sessions.append(
            Session(
                conv_id,
                tuple(events),
                _episodes(conn, conv_id, conv_notes, proof.touches),
                project_key=conv["project_key"],
                harness=conv["harness"] if "harness" in extra else None,
                model=conv["model"] if "model" in extra else None,
                day=(
                    str(conv["started_at"])[:10]
                    if "started_at" in conv_cols and conv["started_at"]
                    else None
                ),
                task_class=classes[0] if classes else None,
                workspace=shown_workspace(workspace),
            )
        )
    return _attach_lineage(sessions, links) if links else sessions


__all__ = [
    "META_KEYS",
    "STATUS_FLAGS",
    "STATUS_KEYS",
    "TurnProof",
    "annotations_by_conv",
    "event_meta",
    "load_board_sessions",
    "prove_turns",
    "scan_roots",
    "workspace_dirs",
]
