"""Deterministic L0 replay verification (``aitopsy replay --verify``).

Reads the live ``blackboard.sqlite`` / ``projection.sqlite`` strictly read-only
(``connect(..., readonly=True)``, WAL untouched, never ``immutable=1``) and never runs
inference, discovery, compile, sinks, or network. Any scratch state lives in a
private ``:memory:`` database (see :mod:`.replay_fold`). Checks, per selected run
(default: every ``COMPLETED`` run):

* evidence pins (``run_evidence_pins`` -> ``projection_evidence_versions`` /
  ``projection_evidence_turns`` when present): turn hashes and ``pin_hash`` recomputed;
  a pre-v7 run with no pin rows falls back to live ``projection_turns`` only when the
  live turns still match its SpanRefs and recorded source revisions;
* every SpanRef the run cites (candidates, artifact evidence, Fold op payloads);
* object byte length + SHA-256 + canonical, contained overflow paths;
* the full Fold log of every affected project (contiguity + deterministic
  ``apply_op`` materialization equality, liveness-overlay tolerant);
* outbox ``payload_hash`` / ``idempotency_key`` (``delivery.v1`` envelopes, legacy
  body-only payloads, ``RETRACT`` envelope reuse).

Pins are recomputed with :func:`aitopsy.evidence.projection_history.pin_hash_of`
from the stored header/turn JSON (read-only SQL here: the history helpers create
their schema, which a read-only replay must never do).
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from aitopsy.board import outbox as obx
from aitopsy.board.objects import ObjectStore, sha256_hex
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError, UsageError, VerificationError
from aitopsy.evidence import projection_history as history
from aitopsy.paths import AppPaths
from aitopsy.policy.taint import UNKNOWN_PROJECT

MAX_FAILURES = 50
PIN_TABLE = "run_evidence_pins"
VERSION_TABLE = "projection_evidence_versions"
TURN_TABLE = "projection_evidence_turns"


@dataclass(slots=True)
class Report:
    failures: list[dict[str, Any]] = field(default_factory=list)
    checked: dict[str, int] = field(default_factory=lambda: dict.fromkeys(
        ("runs", "pins", "spans", "objects", "projects", "outbox"), 0))

    def fail(self, check: str, subject: Any, reason: str) -> None:
        self.failures.append({"check": check, "subject": str(subject)[:160], "reason": reason})


# -- schema + pin helpers (read-only) ------------------------------------------------
def has_table(conn: sqlite3.Connection | None, table: str) -> bool:
    if conn is None:
        return False
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ? AND type IN ('table', 'view')", (table,)
    ).fetchone()
    return row is not None


def turn_hash(text: str) -> str:
    return sha256_hex(text.encode("utf-8"))


def load_pin(
    proj: sqlite3.Connection | None, pin: str
) -> tuple[dict[str, Any], dict[int, dict[str, Any]]] | None:
    """``(header, turn_index -> turn)`` of an intact pinned version, else ``None``.

    Intact means: the stored header + turn JSON recompute to ``pin`` and every turn's
    ``text_hash`` matches its text.
    """
    if proj is None:
        return None
    try:
        return history.load_pin(proj, pin)
    except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
        return None


def span_text(turns: dict[int, str], ref: SpanRef) -> str | None:
    wanted = range(ref.turn_start, ref.turn_end + 1)
    if any(t not in turns for t in wanted):
        return None
    return "\n".join(turns[t] for t in wanted)


# -- runs, pins, spans ---------------------------------------------------------------
def select_runs(conn: sqlite3.Connection, run_id: str | None) -> list[str]:
    if run_id is not None:
        row = conn.execute("SELECT run_id FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise UsageError("unknown run id", details={"run_id": run_id})
        return [run_id]
    return [str(r[0]) for r in conn.execute(
        "SELECT run_id FROM runs WHERE status = 'COMPLETED' ORDER BY created_at, run_id")]


def run_span_refs(conn: sqlite3.Connection, run_id: str) -> list[str]:
    refs = {str(r[0]) for r in conn.execute(
        "SELECT span_ref FROM candidates WHERE run_id = ?", (run_id,))}
    refs |= {str(r[0]) for r in conn.execute(
        "SELECT e.span_ref FROM artifact_evidence e JOIN artifacts a USING (artifact_id) "
        "WHERE a.run_id = ?", (run_id,))}
    for (payload,) in conn.execute(
        "SELECT payload_json FROM project_folds WHERE run_id = ?", (run_id,)
    ):
        try:
            refs |= {str(s) for s in json.loads(payload or "{}").get("span_refs") or []}
        except (ValueError, AttributeError):
            continue
    return sorted(refs)


def run_pins(conn: sqlite3.Connection, run_id: str) -> list[sqlite3.Row]:
    if not has_table(conn, PIN_TABLE):
        return []
    return conn.execute(
        f"SELECT * FROM {PIN_TABLE} WHERE run_id = ? "
        "ORDER BY conv_id", (run_id,),
    ).fetchall()


def _live_turns(proj: sqlite3.Connection | None, conv_id: str) -> dict[int, sqlite3.Row]:
    if proj is None or not has_table(proj, "projection_turns"):
        return {}
    rows = proj.execute(
        "SELECT turn_index, text, source_revision FROM projection_turns WHERE conv_id = ?",
        (conv_id,),
    )
    return {int(r["turn_index"]): r for r in rows}


def check_run(
    conn: sqlite3.Connection, proj: sqlite3.Connection | None, run_id: str, report: Report
) -> None:
    """Pins (or the legacy live fallback) plus every SpanRef the run cites.

    Unpinned (pre-v7) conversations are checked against the live projection: a span
    passes only while the live turns exist and still hash to the cited digest, so
    overwritten or corrupted live text is never certified.
    """
    pinned: dict[str, str | None] = {}
    for pin in run_pins(conn, run_id):
        report.checked["pins"] += 1
        conv, digest = str(pin["conv_id"]), str(pin["pin_hash"])
        pinned[conv] = None  # broken pins must never fall back to live data
        header = history.verify_pin(proj, digest) if proj is not None else None
        if header is None:
            report.fail("pin", f"{run_id}/{conv}", "pin_missing_or_corrupt")
            continue
        try:
            history.check_binding(header, pin, conv)
        except AitopsyError:
            report.fail("pin", f"{run_id}/{conv}", "pin_header_mismatch")
            continue
        pinned[conv] = digest
    live_conv = None
    turns_map: dict[int, str] = {}
    for raw in run_span_refs(conn, run_id):
        report.checked["spans"] += 1
        try:
            ref = SpanRef.parse(raw)
        except AitopsyError:
            report.fail("span", raw, "malformed")
            continue
        if ref.conv_id in pinned:
            digest = pinned[ref.conv_id]
            if digest is None or proj is None:
                continue
            try:
                selected = history.pinned_turn_range(proj, digest, ref.turn_start, ref.turn_end)
                text = span_text({t["turn_index"]: t["text"] for t in selected}, ref)
            except (AitopsyError, ValueError, KeyError, TypeError, sqlite3.Error):
                text = None
            reason = "pinned_turns_missing" if text is None else (
                None if ref.verify(text) else "digest_mismatch")
        else:
            # run_span_refs is sorted. Keep only the current legacy conversation.
            if live_conv != ref.conv_id:
                live_conv = ref.conv_id
                turns_map = {t: str(r["text"]) for t, r in _live_turns(proj, live_conv).items()}
            text = span_text(turns_map, ref)
            reason = "live_turns_missing" if text is None else (
                None if ref.verify(text) else "digest_mismatch")
        if reason:
            report.fail("span", raw, reason)


# -- objects and outbox ----------------------------------------------------------------
def _scoped_artifacts(conn: sqlite3.Connection, run_ids: Sequence[str] | None) -> list[str]:
    if run_ids is None:
        return [str(r[0]) for r in conn.execute("SELECT artifact_id FROM artifacts")]
    out: list[str] = []
    for i in range(0, len(run_ids), 400):
        chunk = tuple(run_ids[i : i + 400])
        marks = ",".join("?" for _ in chunk)
        out.extend(str(r[0]) for r in conn.execute(
            f"SELECT artifact_id FROM artifacts WHERE run_id IN ({marks})", chunk))
    return out


def check_objects(
    conn: sqlite3.Connection, paths: AppPaths, run_ids: Sequence[str] | None, report: Report
) -> None:
    store = ObjectStore(conn, paths.objects_dir)
    if run_ids is None:
        digests = [str(r[0]) for r in conn.execute("SELECT hash FROM objects ORDER BY hash")]
    else:
        found: set[str] = set()
        for i in range(0, len(run_ids), 400):
            chunk = tuple(run_ids[i : i + 400])
            marks = ",".join("?" for _ in chunk)
            found.update(str(r[0]) for r in conn.execute(
                f"SELECT body_hash FROM artifacts WHERE run_id IN ({marks}) UNION "
                f"SELECT o.payload_hash FROM sink_outbox o JOIN artifacts a USING (artifact_id) "
                f"WHERE a.run_id IN ({marks})",
                (*chunk, *chunk),
            ))
        digests = sorted(found)
    for digest in digests:
        if not store.has(digest):
            continue  # legacy body-only outbox payloads are judged by check_outbox
        report.checked["objects"] += 1
        reason = store.verify_object(digest)
        if reason:
            report.fail("object", digest, reason)


def _envelope_reason(store: ObjectStore, row: sqlite3.Row, body_hash: Any) -> str | None:
    if not store.has(row["payload_hash"]):
        return "payload_missing"
    if store.verify_object(row["payload_hash"]):
        return "payload_corrupt"
    try:
        value = json.loads(store.get_bytes(row["payload_hash"]).decode("utf-8"))
    except (ValueError, UnicodeDecodeError):
        value = None
    if isinstance(value, dict) and value.get("schema") == "delivery.v1":
        if str(value.get("artifact_id")) != str(row["artifact_id"]):
            return "envelope_artifact_mismatch"
        if value.get("route_id") not in (None, row["route_id"]):
            return "envelope_route_mismatch"
        return None
    return None if row["payload_hash"] == body_hash else "legacy_payload_mismatch"


def check_outbox(
    conn: sqlite3.Connection, paths: AppPaths, run_ids: Sequence[str] | None, report: Report
) -> None:
    store = ObjectStore(conn, paths.objects_dir)
    arts = set(_scoped_artifacts(conn, run_ids)) if run_ids is not None else None
    bodies = {str(r[0]): r[1] for r in conn.execute("SELECT artifact_id, body_hash FROM artifacts")}
    rows = conn.execute("SELECT * FROM sink_outbox ORDER BY outbox_id").fetchall()
    upserts = {(r["sink_id"], r["artifact_id"], r["route_id"], r["payload_hash"])
               for r in rows if r["op"] == "UPSERT"}
    for row in rows:
        if arts is not None and row["artifact_id"] not in arts:
            continue
        report.checked["outbox"] += 1
        subject = f"outbox:{row['outbox_id']}"
        key = obx.idempotency_key(row["sink_id"], row["artifact_id"], row["op"],
                                  row["payload_hash"], route_id=row["route_id"])
        if key != row["idempotency_key"]:
            report.fail("outbox", subject, "idempotency_key_mismatch")
            continue
        if row["op"] == "RETRACT":
            reused = (row["sink_id"], row["artifact_id"], row["route_id"], row["payload_hash"])
            if reused not in upserts:
                report.fail("outbox", subject, "retract_envelope_not_reused")
            continue
        reason = _envelope_reason(store, row, bodies.get(str(row["artifact_id"])))
        if reason:
            report.fail("outbox", subject, reason)


def affected_projects(conn: sqlite3.Connection, run_ids: Sequence[str]) -> list[str]:
    found: set[str] = set()
    for rid in run_ids:
        found |= {str(r[0]) for r in conn.execute(
            "SELECT DISTINCT COALESCE(project_key, ?) FROM candidates WHERE run_id = ?",
            (UNKNOWN_PROJECT, rid))}
        found |= {str(r[0]) for r in conn.execute(
            "SELECT DISTINCT project_key FROM project_folds WHERE run_id = ?", (rid,))}
    return sorted(found)


def verify_replay(
    conn: sqlite3.Connection,
    proj: sqlite3.Connection | None,
    paths: AppPaths,
    *,
    run_id: str | None = None,
) -> dict[str, Any]:
    """Zero-LLM replay verification; raises ``VerificationError`` (exit 4) on mismatch."""
    from aitopsy.pipeline.replay_fold import verify_fold_logs

    report = Report()
    run_ids = select_runs(conn, run_id)
    try:
        for rid in run_ids:
            report.checked["runs"] += 1
            check_run(conn, proj, rid, report)
    finally:
        if proj is not None:
            history.clear_memo(proj)
    scoped = None if run_id is None else run_ids
    check_objects(conn, paths, scoped, report)
    projects = affected_projects(conn, run_ids)
    report.checked["projects"] = len(projects)
    verify_fold_logs(conn, projects, report)
    check_outbox(conn, paths, scoped, report)
    result: dict[str, Any] = {
        "mode": "verify",
        "run_id": run_id,
        "ok": not report.failures,
        "scope": {
            "runs": "selected" if run_id is not None else "all_completed",
            "fold_logs": "full_log_of_affected_projects",
            "objects_outbox": "run_artifacts" if run_id is not None else "global",
        },
        "checked": dict(report.checked),
        "failures": report.failures[:MAX_FAILURES],
        "llm_calls": 0,
    }
    if report.failures:
        result["failure_total"] = len(report.failures)
        raise VerificationError("replay verification failed", details=result)
    return result


__all__ = [
    "MAX_FAILURES",
    "PIN_TABLE",
    "TURN_TABLE",
    "VERSION_TABLE",
    "Report",
    "affected_projects",
    "check_objects",
    "check_outbox",
    "check_run",
    "has_table",
    "load_pin",
    "run_pins",
    "run_span_refs",
    "select_runs",
    "span_text",
    "turn_hash",
    "verify_replay",
]
