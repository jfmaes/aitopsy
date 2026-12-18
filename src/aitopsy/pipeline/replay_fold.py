"""Fold-log replay (``--verify``) and deterministic L2 refold (``--refold``).

Both work in a private, migrated ``:memory:`` scratch board; the live board is only
read. Replay re-applies a project's recorded Fold ops with their recorded
``created_at`` via the production :func:`~aitopsy.pipeline.fold_checks.apply_op` and
compares the resulting ``decision_records`` / ``open_mysteries`` with the live rows.
Liveness retractions are tombstones (``liveness_retractions``), never Fold ops, so
they are checked as an independent overlay: each must target a record that exists.

Refold reconstructs each affected project's prefix strictly before the run's first
recorded Fold op (restoring only retractions effective at that prefix), loads the
run's candidates with their source metadata, and invokes the production
deterministic folder (``propose=None``, ``workers=1``). The run's existing Fold ops
are never cloned into scratch; only the candidates it recorded as withdrawn before its
Fold are named, so they stay history in the refold as well. Decision creations and
supersession edges are then compared against the recorded ops.

Who typed each cited turn is evidence, not a result, so the refold reads it exactly as
the production Fold does (:class:`~aitopsy.pipeline.fold_checks.AuthorityReader`, run
against the scratch board): :func:`stage_authority` copies, for this run's candidates
and for every earlier candidate behind the prefix, only what that reader consults --
each citing run's evidence pins and frozen segment revisions, the conversations'
current revision and lane, and the ``author_kind`` of the cited turns (no message text,
digest or tool detail), read from the live board in conversation chunks. Given the
projection (opened read-only), a source a later import rewrote is read from the citing
run's digest-verified pin; without it, or with a pin that no longer verifies, the
reader's conservative rule applies (unclassified authorship, never the rewritten
roles). A run that froze no revision keeps the live roles, as in Fold. What the refold
cannot recover (a legacy run re-imported since, a projection lost since the run) or
what a model proposal decided differently stays visible as a difference.
"""

from __future__ import annotations

import inspect
import json
import sqlite3
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, NamedTuple

from aitopsy.board.connection import connect
from aitopsy.board.migrate import migrate
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError, UsageError
from aitopsy.evidence.projection_history import clear_memo
from aitopsy.pipeline.replay import Report, has_table
from aitopsy.policy.taint import UNKNOWN_PROJECT

_DECISION_COLS = ("decision_id", "statement", "status", "superseded_by", "span_refs_json",
                  "created_at")
_MYSTERY_COLS = ("mystery_id", "question", "status", "resolved_by", "span_refs_json",
                 "created_at")
_CREATES = ("ADD_DECISION", "SUPERSEDE")
_CHUNK = 400  # conversations per ``IN (...)`` read of the live board
_SPANS = 300  # cited (conversation, first turn, last turn) per read: 900 bound values
_STAGED = ("conversations", "segment_ledger", "run_evidence_pins", "events")
_ROLE_INSERT = ("INSERT OR IGNORE INTO events (event_id, conv_id, turn_index, author_kind, "
                "text_hash) VALUES (?, ?, ?, ?, '')")


def scratch_board() -> sqlite3.Connection:
    """Fresh migrated in-memory board (FKs off: only the rows replay needs are copied)."""
    conn = connect(":memory:")
    migrate(conn)
    conn.execute("PRAGMA foreign_keys = OFF")
    return conn


def _apply(scratch: sqlite3.Connection, row: sqlite3.Row) -> None:
    from aitopsy.pipeline.fold_checks import apply_op

    payload = json.loads(row["payload_json"] or "{}")
    op = {**payload, "kind": row["op_kind"], "target_id": row["target_id"],
          "new_id": row["new_id"]}
    if "created_at" in inspect.signature(apply_op).parameters:
        apply_op(scratch, row["run_id"], row["project_key"], int(row["seq"]), op,
                 created_at=row["created_at"])
        return
    apply_op(scratch, row["run_id"], row["project_key"], int(row["seq"]), op)
    for table, key in (("decision_records", "decision_id"), ("open_mysteries", "mystery_id")):
        scratch.execute(f"UPDATE {table} SET created_at = ? WHERE {key} = ?",
                        (row["created_at"], row["new_id"]))
    scratch.execute("UPDATE project_folds SET created_at = ? WHERE project_key = ? AND seq = ?",
                    (row["created_at"], row["project_key"], row["seq"]))


def _rows(conn: sqlite3.Connection, table: str, cols: Sequence[str], project: str
          ) -> dict[str, tuple[Any, ...]]:
    out: dict[str, tuple[Any, ...]] = {}
    for row in conn.execute(
        f"SELECT {', '.join(cols)} FROM {table} WHERE project_key = ?", (project,)
    ):
        values = list(row)
        try:
            values[4] = sorted(json.loads(values[4] or "[]"))
        except ValueError:
            values[4] = values[4]
        out[str(values[0])] = tuple(json.dumps(v, sort_keys=True) for v in values)
    return out


def _compare(live: sqlite3.Connection, scratch: sqlite3.Connection, project: str,
             report: Report) -> None:
    for table, cols, label in (("decision_records", _DECISION_COLS, "decision"),
                               ("open_mysteries", _MYSTERY_COLS, "mystery")):
        want, have = _rows(scratch, table, cols, project), _rows(live, table, cols, project)
        for key in sorted(set(want) | set(have)):
            if key not in have:
                report.fail("fold", key, f"{label}_missing")
            elif key not in want:
                report.fail("fold", key, f"{label}_unexplained")
            elif want[key] != have[key]:
                report.fail("fold", key, f"{label}_mismatch")
    if has_table(live, "liveness_retractions"):
        for kind, target in live.execute(
            "SELECT target_kind, target_id FROM liveness_retractions WHERE project_key = ? "
            "AND target_kind = 'decision'", (project,)
        ):
            exists = scratch.execute(
                "SELECT 1 FROM decision_records WHERE decision_id = ?", (target,)).fetchone()
            if exists is None:
                report.fail("fold", f"{kind}:{target}", "retraction_target_missing")


def verify_fold_logs(conn: sqlite3.Connection, projects: Iterable[str], report: Report) -> None:
    """Contiguity + deterministic materialization equality of each project's full log."""
    wanted = sorted(set(projects))
    if not wanted:
        return
    scratch = scratch_board()
    try:
        for project in wanted:
            ops = conn.execute(
                "SELECT * FROM project_folds WHERE project_key = ? ORDER BY seq", (project,)
            ).fetchall()
            if [int(r["seq"]) for r in ops] != list(range(len(ops))):
                report.fail("fold", project, "seq_not_contiguous")
                continue
            try:
                for row in ops:
                    _apply(scratch, row)
            except (sqlite3.Error, ValueError, KeyError, TypeError):
                report.fail("fold", project, "replay_failed")
                continue
            _compare(conn, scratch, project, report)
    finally:
        scratch.close()


# -- refold -------------------------------------------------------------------------
def _copy(live: sqlite3.Connection, scratch: sqlite3.Connection, table: str, where: str,
          params: Sequence[Any]) -> None:
    mine = [str(r[1]) for r in scratch.execute(f"PRAGMA table_info({table})")]
    theirs = {str(r[1]) for r in live.execute(f"PRAGMA table_info({table})")}
    cols = [c for c in mine if c in theirs]
    if not cols:
        return
    rows = live.execute(f"SELECT {', '.join(cols)} FROM {table} WHERE {where}", tuple(params))
    scratch.executemany(
        f"INSERT OR IGNORE INTO {table} ({', '.join(cols)}) VALUES "
        f"({', '.join('?' for _ in cols)})", [tuple(r) for r in rows])


def _pick_run(conn: sqlite3.Connection, run_id: str | None) -> str:
    if run_id is not None:
        if conn.execute("SELECT 1 FROM runs WHERE run_id = ?", (run_id,)).fetchone() is None:
            raise UsageError("unknown run id", details={"run_id": run_id})
        return run_id
    row = conn.execute("SELECT run_id FROM runs WHERE status = 'COMPLETED' "
                       "ORDER BY created_at DESC, run_id DESC").fetchone()
    if row is None:
        raise UsageError("no completed run to refold")
    return str(row[0])


def _stage(live: sqlite3.Connection, scratch: sqlite3.Connection, run_id: str,
           projects: Sequence[str]) -> int:
    """Prefix state + run inputs into scratch; returns ``interleaved_foreign_ops``."""
    interleaved = 0
    for project in projects:
        span = live.execute(
            "SELECT MIN(seq), MAX(seq) FROM project_folds WHERE project_key = ? AND run_id = ?",
            (project, run_id)).fetchone()
        first = span[0] if span and span[0] is not None else None
        prefix = live.execute(
            "SELECT * FROM project_folds WHERE project_key = ? AND (? IS NULL OR seq < ?) "
            "ORDER BY seq", (project, first, first)).fetchall()
        for row in prefix:
            _apply(scratch, row)
        if first is not None:
            interleaved += int(live.execute(
                "SELECT COUNT(*) FROM project_folds WHERE project_key = ? AND seq > ? "
                "AND seq < ? AND COALESCE(run_id, '') <> ?",
                (project, first, span[1], run_id)).fetchone()[0])
        if has_table(live, "liveness_retractions") and has_table(scratch, "liveness_retractions"):
            cutoff = int(first) if first is not None else len(prefix)
            where = "project_key = ? AND next_fold_seq <= ?"
            _copy(live, scratch, "liveness_retractions", where, (project, cutoff))
            _copy(live, scratch, "liveness_checks", "check_id IN (SELECT check_id FROM "
                  "liveness_retractions WHERE project_key = ? AND next_fold_seq <= ?)",
                  (project, cutoff))
        prior = sorted({c for row in prefix
                        for c in json.loads(row["payload_json"] or "{}").get("candidate_ids")
                        or []})
        for i in range(0, len(prior), 400):
            batch = prior[i:i + 400]
            _copy(live, scratch, "candidates",
                  f"candidate_id IN ({','.join('?' * len(batch))})", batch)
    _copy(live, scratch, "runs", "run_id = ?", (run_id,))
    for i in range(0, len(projects), 400):
        batch = projects[i : i + 400]
        marks = ",".join("?" * len(batch))
        _copy(live, scratch, "candidates",
              f"run_id = ? AND COALESCE(project_key, '{UNKNOWN_PROJECT}') IN ({marks})",
              (run_id, *batch))
    for table in ("chat_ledger", "segment_ledger"):
        _copy(live, scratch, table, "run_id = ? AND conv_id IN (SELECT conv_id FROM candidates "
              "WHERE run_id = ?)", (run_id, run_id))
    _copy(live, scratch, "conversations",
          "conv_id IN (SELECT conv_id FROM candidates WHERE run_id = ?)", (run_id,))
    return interleaved


# -- authorship evidence ----------------------------------------------------------------
def _marks(count: int) -> str:
    return ",".join("?" * count)


def _intervals(spans: Iterable[tuple[int, int]]) -> tuple[list[int], list[int]]:
    """Merged inclusive turn intervals (starts, ends): bounded by spans, not by turns."""
    starts: list[int] = []
    ends: list[int] = []
    for low, high in sorted(spans):
        if ends and low <= ends[-1] + 1:
            ends[-1] = max(ends[-1], high)
        else:
            starts.append(low)
            ends.append(high)
    return starts, ends


def _cited(scratch: sqlite3.Connection
           ) -> tuple[dict[str, set[str]], dict[str, tuple[list[int], list[int]]]]:
    """``(run -> conversations, conversation -> cited turns)`` of every staged candidate.

    Keyed as the reader keys them (the run that froze the evidence, the span's own
    conversation), plus each candidate's segment conversation, whose ledger row gives its
    source lane. A span the reader cannot parse is not classified there either.
    """
    runs: dict[str, set[str]] = {}
    spans: dict[str, list[tuple[int, int]]] = {}
    for run_id, conv_id, span_ref in scratch.execute(
        "SELECT run_id, conv_id, span_ref FROM candidates"
    ):
        mine = runs.setdefault(str(run_id or ""), set())
        if conv_id:
            mine.add(str(conv_id))
        try:
            ref = SpanRef.parse(str(span_ref))
        except (AitopsyError, ValueError):
            continue
        mine.add(ref.conv_id)
        spans.setdefault(ref.conv_id, []).append((ref.turn_start, ref.turn_end))
    return runs, {conv: _intervals(found) for conv, found in spans.items()}


def _stage_roles(live: sqlite3.Connection, scratch: sqlite3.Connection, convs: Sequence[str],
                 cited: Mapping[str, tuple[list[int], list[int]]]) -> None:
    """``author_kind`` of the cited turns of ``convs`` (indexed range reads, streamed).

    Nothing but the role is staged (no text, text digest or tool metadata) and no uncited
    turn is read. A conversation none of whose cited turns is on the board keeps one
    marker row (its first turn), so "the board holds a transcript of it" -- the reader's
    test for a rewritten source -- is exactly as true as on the live board.
    """
    spans = [(conv, low, high) for conv in convs if conv in cited
             for low, high in zip(*cited[conv], strict=True)]
    found: set[str] = set()

    def rows(cursor: Iterable[Any]) -> Iterator[tuple[Any, ...]]:
        for event_id, conv, turn, author in cursor:
            found.add(str(conv))
            yield event_id, conv, turn, author

    for start in range(0, len(spans), _SPANS):
        part = spans[start:start + _SPANS]
        scratch.executemany(_ROLE_INSERT, rows(live.execute(
            f"WITH cited(conv, low, high) AS (VALUES {','.join(['(?, ?, ?)'] * len(part))}) "
            "SELECT e.event_id, e.conv_id, e.turn_index, e.author_kind FROM cited "
            "CROSS JOIN events e ON e.conv_id = cited.conv "
            "AND e.turn_index BETWEEN cited.low AND cited.high",
            [value for span in part for value in span])))
    missing = [conv for conv in convs if conv in cited and conv not in found]
    if missing:  # every conversation here fits one ``IN (...)`` read (``_CHUNK``)
        scratch.executemany(_ROLE_INSERT, live.execute(
            "SELECT e.event_id, e.conv_id, e.turn_index, e.author_kind FROM events e "
            f"WHERE e.conv_id IN ({_marks(len(missing))}) AND e.turn_index = "
            "(SELECT MIN(x.turn_index) FROM events x WHERE x.conv_id = e.conv_id)", missing))


def stage_authority(live: sqlite3.Connection, scratch: sqlite3.Connection, *,
                    chunk: int | None = None) -> dict[str, int]:
    """Stage the authorship evidence of every candidate already staged in ``scratch``.

    Exactly the inputs :class:`~aitopsy.pipeline.fold_checks.AuthorityReader` reads from a
    board, for each citing ``(run, conversation)``: the run's evidence pins and segment
    revisions, the conversation row (current revision, lane) and the ``author_kind`` of
    its cited turns. Read from ``live`` (only read) by run and conversation chunks of
    ``chunk`` (default :data:`_CHUNK`), never per candidate; ``scratch`` must hold the
    candidates first (see :func:`refold_board`). Returns the staged row count of each
    table, for inspection.
    """
    chunk = max(1, min(int(chunk or _CHUNK), 900))  # within SQLite's 999 bound values
    runs, cited = _cited(scratch)
    convs = sorted(set(cited).union(*runs.values()))
    for start in range(0, len(convs), chunk):
        part = convs[start:start + chunk]
        _copy(live, scratch, "conversations", f"conv_id IN ({_marks(len(part))})", part)
        _stage_roles(live, scratch, part, cited)
    pins = has_table(live, "run_evidence_pins")
    for run_id in sorted(runs):
        mine = sorted(runs[run_id])
        for start in range(0, len(mine), chunk):
            part = mine[start:start + chunk]
            where = f"run_id = ? AND conv_id IN ({_marks(len(part))})"
            _copy(live, scratch, "segment_ledger", where, (run_id, *part))
            if pins:
                _copy(live, scratch, "run_evidence_pins", where, (run_id, *part))
    return {table: int(scratch.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
            for table in _STAGED}


def _ops(conn: sqlite3.Connection, run_id: str) -> tuple[set[str], set[tuple[str, str]]]:
    created: set[str] = set()
    edges: set[tuple[str, str]] = set()
    for row in conn.execute(
        "SELECT op_kind, new_id, target_id FROM project_folds WHERE run_id = ?", (run_id,)
    ):
        if row[0] in _CREATES and row[1]:
            created.add(str(row[1]))
        if row[0] == "SUPERSEDE" and row[1] and row[2]:
            edges.add((str(row[1]), str(row[2])))
    return created, edges


def _projects(conn: sqlite3.Connection, run_id: str) -> list[str]:
    return sorted({str(r[0]) for r in conn.execute(
        "SELECT DISTINCT COALESCE(project_key, ?) FROM candidates WHERE run_id = ?",
        (UNKNOWN_PROJECT, run_id))} | {str(r[0]) for r in conn.execute(
        "SELECT DISTINCT project_key FROM project_folds WHERE run_id = ?", (run_id,))})


class RefoldBoard(NamedTuple):
    """One refold's private in-memory board (valid inside :func:`refold_board` only)."""

    scratch: sqlite3.Connection
    run_id: str
    interleaved_foreign_ops: int
    staged: dict[str, int]  # authorship evidence rows (:func:`stage_authority`)


@contextmanager
def refold_board(conn: sqlite3.Connection, *, run_id: str | None = None,
                 proj: sqlite3.Connection | None = None, fold: bool = True
                 ) -> Iterator[RefoldBoard]:
    """The inspectable scratch board of a refold of ``run_id`` (default: latest completed).

    Staged (prefix, inputs, authorship evidence) and, unless ``fold=False``, folded by the
    production deterministic folder with this run's recorded withheld candidates.
    ``conn`` and ``proj`` (the projection, read-only) are only read; the board is
    discarded on exit.
    """
    from aitopsy.pipeline.fold import fold_run
    from aitopsy.pipeline.fold_withheld import recorded_held

    rid = _pick_run(conn, run_id)
    scratch = scratch_board()
    try:
        interleaved = _stage(conn, scratch, rid, _projects(conn, rid))
        staged = stage_authority(conn, scratch)
        if fold:
            fold_run(scratch, rid, propose=None, workers=1, proj=proj,
                     held=recorded_held(conn, rid))
        yield RefoldBoard(scratch, rid, interleaved, staged)
    finally:
        scratch.close()
        if proj is not None:
            clear_memo(proj)  # pins verified for this refold only


def refold_run(conn: sqlite3.Connection, *, run_id: str | None = None,
               proj: sqlite3.Connection | None = None) -> dict[str, Any]:
    """Deterministically refold one run (default: latest completed) in scratch.

    ``proj`` (the projection, opened read-only) resolves the authorship of a source a later
    import rewrote from the run's verified pin, as Fold does; without it that authorship
    stays unclassified (conservative), which a difference then reports.
    """
    started = time.monotonic()
    rid = _pick_run(conn, run_id)
    candidates = int(conn.execute(
        "SELECT COUNT(*) FROM candidates WHERE run_id = ?", (rid,)).fetchone()[0])
    recorded, rec_edges = _ops(conn, rid)
    has_ops = conn.execute(
        "SELECT 1 FROM project_folds WHERE run_id = ? LIMIT 1", (rid,)).fetchone() is not None
    basis = "prefix_before_first_run_op" if has_ops else "current_head_no_recorded_ops"
    with refold_board(conn, run_id=rid, proj=proj) as board:
        refolded, new_edges = _ops(board.scratch, rid)
        interleaved = board.interleaved_foreign_ops
    return {
        "mode": "refold",
        "run_id": rid,
        "basis": basis,
        "candidates": candidates,
        "decisions": {"recorded": len(recorded), "refolded": len(refolded),
                      "delta": len(refolded) - len(recorded)},
        "supersede_edges": {
            "recorded": len(rec_edges),
            "refolded": len(new_edges),
            "added": [list(e) for e in sorted(new_edges - rec_edges)],
            "removed": [list(e) for e in sorted(rec_edges - new_edges)],
        },
        "interleaved_foreign_ops": interleaved,
        "elapsed_ms": int((time.monotonic() - started) * 1000),
        "llm_calls": 0,
    }


__all__ = ["RefoldBoard", "refold_board", "refold_run", "scratch_board", "stage_authority",
           "verify_fold_logs"]
