"""Suppressing one note withdraws its passage from another note citing the same message.

Synthetic Claude Code sessions go through the real CLI (plan-run, work claim/submit, run,
verify, replay, sync, suppress, ``search --browse``, ``report --full``, ``show``) into a
local SQLite knowledge base. One message holds two independent sentences; a pull worker
submits a note quoting the first (QUOTE) and a second note that cites the whole message
(containing it), only the independent sentence, or the same message repeated later in the
chat. After ``aitopsy suppress`` of the QUOTE note:

* a note whose citation returns a withdrawn character leaves search, the report and the
  knowledge base, whether it was queued, delivered, or in flight, and in the repeat;
* a note citing only the independent sentence stays, and ``show`` still opens that sentence
  live and as the run froze it; the overlapping note gets no tombstone of its own;
* ``--dry-run`` counts and writes nothing; a repeated request is a no-op; a board where an
  earlier build recorded only the original suppression is still filtered by every reader and
  a repeated request retires its copy; a failed retirement rolls back and a retry completes;
* scoped sync, a recompile of the same run, ``verify --level all`` (18 invariants) and
  ``replay --verify`` stay green.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest

from aitopsy.board import outbox
from aitopsy.board.connection import connect, immediate
from aitopsy.config import load_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import BoardBusyError
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import parse_data_block
from aitopsy.pipeline import suppress as suppress_mod
from aitopsy.pipeline.compile import artifact_id_for, compile_run

QUOTE = "Set the redwood cache timeout in src/cache.py to 30 seconds."
OTHER = "Keep marine manifests in src/cellar.py for nightly reporting."
MSG = f"{QUOTE} {OTHER}"
OVERLAP = "suppressed:TIER0_COMPLIANCE:overlap"


def _cli(root: Path) -> gd.Cli:
    return gd.pull_cli(root, sink={"kind": "sqlite", "destination": str(root / "kb.sqlite"),
                                   "options": {"accept_private": True}})


def _session(root: Path, n: int, project: str, turns: list[tuple[str, str]]) -> Path:
    workspace = root / project
    workspace.mkdir(parents=True, exist_ok=True)
    sid = f"00000000-0000-4000-8000-{n:012d}"
    folder = root / f"feed{n}"
    log = folder / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("".join(json.dumps({
        "type": role, "uuid": f"case-{n}-{i}", "sessionId": sid, "cwd": str(workspace),
        "message": {"role": role, "content": text},
        "timestamp": f"2026-03-{n:02d}T12:0{i}:00Z"}) + "\n" for i, (role, text) in
        enumerate(turns)), encoding="utf-8")
    return folder


def _run(cli: gd.Cli, folder: Path, notes: list[tuple[str, int, str]]) -> str:
    """plan-run, one honest submission quoting ``(text, turn, anchor)`` notes, run."""
    plan = cli("plan-run", "--root", str(folder))["plan_id"]
    lease = cli("work", "claim", "--worker", "nested-citations", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(t["text"] for t in unit["turns"] if t["turn"] == turn)
    candidates = [{"kind": "knowledge_doc", "claim": text, "quote": text, "quote_turn": at,
                   "anchors": [anchor], "bucket": "general_dev"} for text, at, anchor in notes]
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Set the cache timeout", "outcome": "resolved"}],
        "candidates": candidates}]}
    assert cli("work", "submit", lease["lease_id"],
               cli.write_json(f"{lease['pack_id']}.json", sub))["accepted"]
    out = cli("run", "--plan", plan)
    assert out["status"] == "COMPLETED", out
    return str(plan)


@contextlib.contextmanager
def _board(cli: gd.Cli) -> Any:
    conn = connect(resolve_paths(state_dir=cli.state_dir, config=cli.config).board_path)
    try:
        yield conn
    finally:
        conn.close()


def _decisions(cli: gd.Cli, key: str) -> dict[str, str]:
    with _board(cli) as conn:
        return {str(st): str(did) for did, st in conn.execute(
            "SELECT decision_id, statement FROM decision_records WHERE project_key = ?", (key,))}


def _docs(root: Path) -> str:
    path = root / "kb.sqlite"
    if not path.exists():
        return ""
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as kb:
        return json.dumps([b for (b,) in kb.execute(
            "SELECT body FROM documents WHERE kind = 'knowledge_doc'")])


def _views(cli: gd.Cli, root: Path, key: str) -> dict[str, str]:
    found = cli("search", "--browse", "--project", key, "--limit", "10")["results"]
    report = cli("report", "--full")
    html = Path(report["files"]["html"]).read_text(encoding="utf-8")
    return {"browse": json.dumps([r for r in found if r["kind"] == "knowledge_doc"]),
            "report": json.dumps(report) + html, "copies": _docs(root)}


def _sync(cli: gd.Cli, *args: str) -> dict[str, Any]:
    _code, payload = cli.raw("sync", *args)
    return payload.get("data", payload)


def _green(cli: gd.Cli, *runs: str) -> None:
    for run in runs:
        out = cli("verify", "--run", run, "--level", "all")
        assert out["ok"] and len(out["invariants"]) == 18, out
    assert cli("replay", "--verify")["ok"]


def _independent_opens(cli: gd.Cli, key: str, run: str, conv: str, turn: int) -> bool:
    ref = SpanRef.from_text(conv, turn, turn, MSG, len(QUOTE) + 1, len(MSG)).format()
    return all(OTHER in json.dumps(cli.raw("show", ref, "--project", key, *extra)[1])
               for extra in ((), ("--run", run)))


def _rows(cli: gd.Cli, aid: str) -> list[tuple[str, str, str | None]]:
    with _board(cli) as conn:
        return [(str(op), str(state), err) for op, state, err in conn.execute(
            "SELECT op, state, last_error FROM sink_outbox WHERE artifact_id = ? "
            "ORDER BY outbox_id", (aid,))]


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith("-shm")
            and not (p.name.endswith("-wal") and p.stat().st_size == 0)}


def _setup(root: Path, *, second: str, repeat: bool) -> tuple[gd.Cli, str, str, str]:
    """Two notes on one message; returns ``(cli, run, project key, conversation)``."""
    cli = _cli(root)
    turns = [("user", MSG), ("assistant", "I will check the cache configuration.")]
    if repeat:
        turns.append(("user", MSG))
    folder = _session(root, 1, "lagoon", turns)
    text = MSG if second == "containing" else OTHER
    run = _run(cli, folder, [(QUOTE, 0, "src/cache.py"),
                             (text, 2 if repeat else 0, "src/cellar.py")])
    key = project_key_for_path(str(root / "lagoon"))
    assert key is not None
    with _board(cli) as conn:
        (conv,) = conn.execute("SELECT conv_id FROM chat_ledger WHERE run_id = ?",
                               (run,)).fetchone()
    return cli, run, key, str(conv)


@pytest.mark.parametrize(("queued", "repeat", "second", "target"), [
    (False, False, "containing", "decision"), (False, True, "containing", "artifact"),
    (True, False, "containing", "artifact"), (True, True, "containing", "decision"),
    (False, True, "independent", "decision"), (True, False, "independent", "artifact"),
])
def test_an_overlapping_note_leaves_every_view_and_the_independent_one_stays(
        tmp_path: Path, queued: bool, repeat: bool, second: str, target: str) -> None:
    cli, run, key, conv = _setup(tmp_path, second=second, repeat=repeat)
    if not queued:
        assert _sync(cli)["ok"]
    notes = _decisions(cli, key)
    longer = notes[MSG if second == "containing" else OTHER]
    victim = notes[QUOTE] if target == "decision" else artifact_id_for(key, notes[QUOTE])
    before = _views(cli, tmp_path, key)
    assert "marine" in before["report"] and ("marine" in before["copies"]) is not queued
    out = cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE")
    overlapping = second == "containing"
    assert out["overlapping_copies"] == int(overlapping), out
    assert _sync(cli)["ok"]
    after = _views(cli, tmp_path, key)
    for view, text in after.items():
        assert "redwood" not in text, view
        assert ("marine" in text) is not overlapping, view
    aid = artifact_id_for(key, longer)
    rows = _rows(cli, aid)
    if overlapping and queued:  # never sent: cancelled on the suppression's own path
        assert rows == [("UPSERT", "RETRACTED", f"cancelled: {OVERLAP}")]
    elif overlapping:  # delivered: one retract reusing the write, then the copy left
        assert [(op, state) for op, state, _e in rows] == [("UPSERT", "RETRACTED"),
                                                           ("RETRACT", "COMMITTED")]
    with _board(cli) as conn:  # no tombstone of its own: the original stays authoritative
        assert conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                            (aid,)).fetchone()[0] == "VERIFIED"
        assert not conn.execute("SELECT 1 FROM artifact_suppressions WHERE target_id IN (?, ?)",
                                (aid, longer)).fetchall()
    assert _independent_opens(cli, key, run, conv, 2 if repeat else 0)
    assert _independent_opens(cli, key, run, conv, 0)
    _green(cli, run)


def test_suppressing_the_whole_message_withdraws_every_note_inside_it_in_that_chat_only(
        tmp_path: Path) -> None:
    cli, run, key, conv = _setup(tmp_path, second="containing", repeat=False)
    other_chat = _session(tmp_path, 2, "harbor", [
        ("user", MSG), ("assistant", "I will check the cache configuration.")])
    elsewhere = _run(cli, other_chat, [(QUOTE, 0, "src/cache.py")])
    assert _sync(cli)["ok"]
    harbor = project_key_for_path(str(tmp_path / "harbor"))
    assert harbor is not None
    whole = artifact_id_for(key, _decisions(cli, key)[MSG])
    out = cli("suppress", "--ids", whole, "--reason", "TIER0_COMPLIANCE")
    assert out["overlapping_copies"] == 1  # the QUOTE note is contained in the message
    assert _sync(cli)["ok"]
    assert "redwood" not in _views(cli, tmp_path, key)["browse"]
    projects = cli("report", "--full")["projects"]  # the report lists every project
    assert "redwood" not in json.dumps(projects[key]["active_decisions"])
    assert projects[key]["withheld"]["active_decisions"]  # counted, never shown
    # the identical message in another chat is not withdrawn by its words
    assert "redwood" in json.dumps(projects[harbor]["active_decisions"])
    kept = json.dumps(cli("search", "--browse", "--project", harbor, "--limit", "10"))
    assert "redwood" in kept and "redwood" in _docs(tmp_path)
    with _board(cli) as conn:
        (other,) = conn.execute("SELECT conv_id FROM chat_ledger WHERE run_id = ?",
                                (elsewhere,)).fetchone()
    shown = cli.raw("show", SpanRef.from_text(str(other), 0, 0, MSG, 0, len(QUOTE)).format(),
                    "--project", harbor)[1]
    assert QUOTE in json.dumps(shown)
    withheld = cli.raw("show", SpanRef.from_text(conv, 0, 0, MSG, 0, len(QUOTE)).format(),
                       "--project", key)[1]
    assert "redwood" not in json.dumps(withheld)
    _green(cli, run, elsewhere)


def test_dry_run_earlier_board_rollback_retry_and_repeated_requests(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli, run, key, conv = _setup(tmp_path, second="containing", repeat=True)
    assert _sync(cli)["ok"]
    notes = _decisions(cli, key)
    victim, longer = notes[QUOTE], artifact_id_for(key, notes[MSG])
    state = tmp_path / "state"
    before = _tree(state)
    dry = cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE", "--dry-run")
    assert dry["dry_run"] and dry["overlapping_copies"] == 1 and dry["applied"] == {}
    assert _tree(state) == before  # a dry run writes nothing

    # An earlier build recorded the suppression without retiring the overlapping copy.
    with monkeypatch.context() as patch:
        patch.setattr(suppress_mod, "_overlapping", lambda *a, **k: [])
        cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE")
    assert _sync(cli)["ok"]
    views = _views(cli, tmp_path, key)
    assert "marine" in views["copies"]  # still delivered by the earlier build ...
    assert "redwood" not in views["browse"] and "redwood" not in views["report"]  # ... unread
    _green(cli, run)

    # A failed retirement rolls back its batch; the recorded suppression stays.
    real = outbox.retire_routes

    def failing(conn: sqlite3.Connection, aid: str, *args: Any, **kw: Any) -> Any:
        if aid == longer:
            raise BoardBusyError("synthetic writer failure")
        return real(conn, aid, *args, **kw)

    with monkeypatch.context() as patch:
        patch.setattr(suppress_mod.outbox, "retire_routes", failing)
        code, _payload = cli.raw("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE")
    assert code != 0
    assert [(op, state) for op, state, _e in _rows(cli, longer)] == [("UPSERT", "COMMITTED")]

    # The retry retires the copy on the production path; a repeat changes nothing.
    done = cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE")
    assert done["applied"]["overlapping_copies_retired"] == 1
    assert done["applied"]["overlap_retracts_enqueued"] == 1
    again = cli("suppress", "--ids", victim, "--reason", "TIER0_COMPLIANCE")
    assert not any(n for k, n in again["applied"].items() if k.startswith("overlap")), again
    assert again["overlapping_copies"] == 1  # still found, nothing left to retire
    assert _sync(cli)["ok"]
    assert "marine" not in _docs(tmp_path) and "redwood" not in _docs(tmp_path)
    assert _independent_opens(cli, key, run, conv, 2)
    _green(cli, run)


def test_in_flight_copy_scoped_sync_and_recompile(tmp_path: Path) -> None:
    cli, run, key, _conv = _setup(tmp_path, second="containing", repeat=False)
    notes = _decisions(cli, key)
    longer = artifact_id_for(key, notes[MSG])
    with _board(cli) as conn:  # a sync that crashed while writing the longer note
        (oid,) = conn.execute("SELECT outbox_id FROM sink_outbox WHERE artifact_id = ? "
                              "AND op = 'UPSERT'", (longer,)).fetchone()
        assert outbox.claim_item(conn, int(oid)) is not None
        with immediate(conn):
            conn.execute("UPDATE sink_outbox SET updated_at = '2026-01-01T00:00:00.000000Z' "
                         "WHERE outbox_id = ?", (oid,))
    cli("suppress", "--ids", notes[QUOTE], "--reason", "TIER0_COMPLIANCE")
    assert [op for op, _s, _e in _rows(cli, longer)] == ["UPSERT", "RETRACT"]
    synced = _sync(cli, "--retry", "--run", run)
    assert synced["ok"], synced
    assert "marine" not in _docs(tmp_path) and "redwood" not in _docs(tmp_path)
    paths = resolve_paths(state_dir=cli.state_dir, config=cli.config)
    with _board(cli) as conn:
        compile_run(conn, paths, load_config(cli.config), run, {"verdicts": {}})
        assert conn.execute("SELECT COUNT(*) FROM sink_outbox WHERE artifact_id = ? "
                            "AND state IN ('PENDING', 'IN_FLIGHT', 'FAILED_RETRYABLE')",
                            (longer,)).fetchone()[0] == 0
        outcome = conn.execute("SELECT outcome, reason FROM decision_outcomes WHERE run_id = ? "
                               "AND decision_id = ?", (run, notes[MSG])).fetchone()
        assert tuple(outcome) == ("SUPPRESSED", "suppressed_evidence")
    assert _sync(cli)["ok"] and "marine" not in _docs(tmp_path)
    _green(cli, run)


def test_an_earlier_board_holds_a_queued_copy_until_the_request_is_repeated(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli, run, key, _conv = _setup(tmp_path, second="containing", repeat=False)  # never synced
    notes = _decisions(cli, key)
    with monkeypatch.context() as patch:  # an earlier build: only the original is retired
        patch.setattr(suppress_mod, "_overlapping", lambda *a, **k: [])
        cli("suppress", "--ids", notes[QUOTE], "--reason", "TIER0_COMPLIANCE")
    held = _sync(cli)
    assert held["ok"] is False and held["blocked"] >= 1  # the delivery review never sends it
    assert "marine" not in _docs(tmp_path) and "redwood" not in _docs(tmp_path)
    done = cli("suppress", "--ids", notes[QUOTE], "--reason", "TIER0_COMPLIANCE")
    assert done["applied"]["overlap_outbox_cancelled"] == 1
    assert _sync(cli)["ok"] and "marine" not in _docs(tmp_path)
    _green(cli, run)
