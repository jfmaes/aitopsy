"""Synthetic frozen boards for the ``review-loss`` recovery tests (test helpers only).

Every board is written by the test itself under ``tmp_path`` (never by the command under
test): conversations with explicit turn authors and kinds, one compiled document per
case citing one turn, a frozen run ``r`` and its pins. All text is invented.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from aitopsy.board.connection import connect, immediate
from aitopsy.board.migrate import load_migrations, migrate
from aitopsy.board.objects import ObjectStore
from aitopsy.evidence import projection_history as ph
from aitopsy.evidence.episodes import make_span_ref
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline.compile import render_body

PROJECT = "harbor-a"
TRUST = {"human_typed": "TRUSTED_USER", "human_pasted": "TRUSTED_USER",
         "assistant": "UNTRUSTED_TOOL_OR_WEB", "peer_agent": "PEER_AGENT"}


@dataclass
class Case:
    """One conversation and the document compiled from it.

    ``turns`` are ``(author, kind, text)``; the document cites turn ``cite`` (default: the
    first ``thinking`` turn) and states ``statement``. ``suppress`` adds evidence
    suppressions (``(-1, -1)`` withdraws the whole conversation).
    """

    statement: str
    turns: list[tuple[str, str, str]]
    cite: int | None = None
    status: str = "VERIFIED"
    lane: str = "local_only"
    project: str = PROJECT
    rationales: list[str] | None = None
    aid: str | None = None
    kind: str = "knowledge_doc"
    state: str = "MAPPED_SIGNAL"
    suppress: Sequence[tuple[int, int]] = field(default_factory=tuple)
    document: bool = True


def board_path(root: Path) -> Path:
    return root / "state" / "blackboard.sqlite"


def seed(root: Path, cases: dict[str, Case], *, latest: bool = False,
         run: str = "r") -> dict[str, dict[str, Any]]:
    """Write a board (schema 009, or the latest with ``latest``) and pin run ``run``."""
    state = root / "state"
    state.mkdir(parents=True, exist_ok=True)
    labels: dict[str, dict[str, Any]] = {}
    with contextlib.closing(connect(state / "blackboard.sqlite")) as db, \
            contextlib.closing(open_projection(state / "projection.sqlite")) as proj:
        migrate(db, load_migrations() if latest else load_migrations()[:9])
        with immediate(db):
            db.execute("INSERT OR IGNORE INTO source_stores (store_id, adapter_id, root_path, "
                       "kind, status, discovered_at) VALUES ('st', 'antigravity', 'r', 'd', "
                       "'READY', 'n')")
            db.execute("INSERT OR IGNORE INTO snapshots (snapshot_id, store_id, method, path, "
                       "digest, created_at) VALUES ('v1', 'st', 'file_copy', 'p', 'd', 'n')")
            db.execute("INSERT OR IGNORE INTO runs (run_id, status, created_at) "
                       "VALUES (?, 'COMPLETED', 'n')", (run,))
        store = ObjectStore(db, state / "objects")
        for n, (label, case) in enumerate(cases.items()):
            conv = f"c{n:06d}"
            refs = conversation(db, proj, conv, case.turns, project=case.project,
                                lane=case.lane)
            texts = [t for _a, _k, t in case.turns]
            with immediate(db):
                db.execute("INSERT INTO chat_ledger (run_id, conv_id, state, turn_count, "
                           "segment_count, updated_at) VALUES (?, ?, 'MAPPED_SIGNAL', ?, 1, "
                           "'n')", (run, conv, len(texts)))
                db.execute("INSERT INTO segment_ledger (run_id, conv_id, segment_idx, "
                           "turn_start, turn_end, state, source_rev, updated_at, "
                           "pinned_project, pinned_lane, knowledge_verdict) VALUES "
                           "(?, ?, 0, 0, ?, ?, 'v1', 'n', ?, ?, 'SIGNAL')",
                           (run, conv, len(texts), case.state, case.project, case.lane))
                for start, end in case.suppress:
                    db.execute("INSERT INTO evidence_suppressions VALUES (?, ?, ?, 'fixture', "
                               "'OPERATOR_RETRACT', 'n')", (conv, start, end))
            aid = case.aid or f"ar_{n:020x}"
            cite = case.cite if case.cite is not None else next(
                (i for i, (_a, k, _t) in enumerate(case.turns) if k == "thinking"), 0)
            if case.document:
                body = render_body(case.statement, case.statement, [(refs[cite], texts[cite])],
                                   rationales=case.rationales)
                with immediate(db):
                    db.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, "
                               "privacy_lane, status, run_id, created_at, updated_at, "
                               "project_key, bucket) VALUES (?, ?, ?, ?, ?, ?, ?, 'n', 'n', ?, "
                               "'general_dev')",
                               (aid, case.kind, case.statement,
                                store.put_text(body, kind="artifact"), case.lane, case.status,
                                run, case.project or None))
                    db.execute("INSERT INTO artifact_evidence VALUES (?, ?, 'pullback', 1)",
                               (aid, refs[cite]))
            labels[label] = {"aid": aid, "conv": conv, "refs": refs, "texts": texts,
                             "statement": case.statement, "cite": cite}
        ph.ensure_history_schema(proj)
        ph.pin_run_evidence(db, proj, run)
    return labels


def conversation(db: sqlite3.Connection, proj: sqlite3.Connection, conv: str,
                 turns: Sequence[tuple[str, str, str]], *, project: str = PROJECT,
                 lane: str = "local_only", revision: str = "v1") -> list[str]:
    """One conversation on the board and in the projection; returns whole-turn refs."""
    by_turn = {i: text for i, (_a, _k, text) in enumerate(turns)}
    with immediate(db):
        db.execute("INSERT INTO conversations (conv_id, store_id, native_id, turn_count, "
                   "snapshot_id, harness, project_key, privacy_lane) VALUES "
                   "(?, 'st', ?, ?, ?, 'antigravity', ?, ?)",
                   (conv, conv, len(turns), revision, project or None, lane))
        for i, (author, kind, text) in enumerate(turns):
            db.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                       "message_kind, trust_tier, ts, text_hash, char_len) VALUES "
                       "(?, ?, ?, ?, ?, ?, '2026-01-02', ?, ?)",
                       (f"{conv}-{i}", conv, i, author, kind,
                        TRUST.get(author, "UNTRUSTED_TOOL_OR_WEB"),
                        hashlib.sha256(text.encode()).hexdigest(), len(text)))
    refs = [make_span_ref(conv, by_turn, i).format() for i in by_turn]
    with proj:
        for i, (author, kind, text) in enumerate(turns):
            proj.execute("INSERT INTO projection_turns (event_id, conv_id, turn_index, "
                         "author_kind, message_kind, span_ref, project_id, privacy_lane, "
                         "source_revision, policy_version, text) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                         (f"{conv}-{i}", conv, i, author, kind, refs[i], project or None, lane,
                          revision, "policy.v1", text))
    return refs


def files(root: Path) -> dict[str, str]:
    """Every file digest and directory under the state dir (a reader creates none)."""
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            if p.is_file() else "dir" for p in (root / "state").rglob("*")
            if not p.name.endswith(("-wal", "-shm"))}


def write(root: Path, sql: str, params: Sequence[Any] = ()) -> None:
    """Test setup only: a direct board write before the command under test runs."""
    with contextlib.closing(connect(board_path(root))) as db, immediate(db):
        db.execute(sql, params)


def dumps(value: Any) -> str:
    return json.dumps(value, sort_keys=True)
