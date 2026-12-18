"""An explicit withdrawal reaches the copies of a note that repeats it in the same chat.

Synthetic Claude Code sessions through the real CLI (plan-run, work claim/submit, run, sync,
suppress, ``search --browse``, ``report --full``, ``show``, verify, replay) into a local
SQLite knowledge base.

* Edited original. A typed message of two sentences is sent twice in one chat; one note
  quotes its first sentence (QUOTE) at the first position, a second note cites the repeat --
  the whole message or only the independent sentence. A later import appends to the first
  message, so only the run's pin still proves the repeat. ``aitopsy suppress`` of the QUOTE
  note retires the whole-message note on the suppression's own path (an unsent write is
  cancelled; a delivered copy is retracted and gone after sync) and keeps the independent
  note, whose sentence ``show`` and ``show --run`` still open. ``--dry-run`` counts the same
  and writes nothing, a second request changes nothing, the retired note gets no tombstone,
  and one sync proves the chat once for all its notes.
* Range repeat. ``suppress --evidence`` of a later verbatim repeat of a delivered note's
  message retires that copy, also when the repeat was edited before the withdrawal; the same
  words in another project stay delivered and withdrawing the reply retires nothing. A write
  that was never attempted stays queued and the delivery review reports it ``blocked``; a
  delivery interrupted in flight is retracted behind it. A withdrawal written without
  ``suppress`` is no request to clean a destination: another request in the same chat
  leaves that copy alone, the owner's own request for the range retires it.
* Limits. Without a projection the request still applies and retires only what current
  positions prove; with it back, repeating the request retires the copy. A damaged pin holds
  the chat for the readers but is no proof to remove a copy. ``--no-cascade`` leaves the
  overlapping memory map's delivery alone.
* ``verify --level all`` (18 invariants) and ``replay --verify`` stay green.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest

from aitopsy.board import outbox
from aitopsy.board.connection import connect, immediate
from aitopsy.board.suppressions import SuppressionIndex, record_evidence
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence import withdrawn_repeats as wr
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import parse_data_block
from aitopsy.pipeline.compile import artifact_id_for

QUOTE = "Set the redwood cache timeout in src/cache.py to 30 seconds."
OTHER = "Keep marine manifests in src/cellar.py for nightly reporting."
MSG = f"{QUOTE} {OTHER}"
TAIL = " Check the independent queue tomorrow."
REPLY = "I will check the cache configuration."
SETTING = ("Set the database connection pool timeout in src/cache.py to 30 seconds before "
           "retrying failed requests during staging deployments.")
ARCHIVE = "Rotate the audit archive in src/archive.py every Sunday before the weekly backup."
OVERLAP = "suppressed:TIER0_COMPLIANCE:overlap"
HELD = {"rule": "grounding.suppressed", "withdrawal": "repeat"}
RETIRED = {"overlap_retracts_enqueued": 1, "overlapping_copies_retired": 1}  # one copy, retracted

Note = tuple[str, int, str]  # (quoted text, quote turn, anchor)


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


def _edit(folder: Path, turn: int) -> None:
    """What a later export holds: ``TAIL`` appended to one message."""
    (log,) = folder.rglob("*.jsonl")
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    rows[turn]["message"]["content"] += TAIL
    log.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def _run(cli: gd.Cli, folder: Path, notes: list[Note],
         episodes: list[dict[str, Any]] | None = None) -> str:
    """plan-run, one honest submission quoting ``notes``, run."""
    plan = cli("plan-run", "--root", str(folder))["plan_id"]
    lease = cli("work", "claim", "--worker", "repeat-retirement", "--run", plan)["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(t["text"] for t in unit["turns"] if t["turn"] == turn)
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": episodes or [{"turn_start": unit["turn_start"],
                                  "turn_end": unit["turn_end"],
                                  "intent": "Set the cache timeout", "outcome": "resolved"}],
        "candidates": [{"kind": "knowledge_doc", "claim": text, "quote": text,
                        "quote_turn": at, "anchors": [anchor], "bucket": "general_dev"}
                       for text, at, anchor in notes]}]}
    assert cli("work", "submit", lease["lease_id"],
               cli.write_json(f"{lease['pack_id']}.json", sub))["accepted"]
    out = cli("run", "--plan", plan)
    assert out["status"] == "COMPLETED", out
    return str(plan)


@contextlib.contextmanager
def _board(cli: gd.Cli) -> Iterator[sqlite3.Connection]:
    conn = connect(resolve_paths(state_dir=cli.state_dir, config=cli.config).board_path)
    try:
        yield conn
    finally:
        conn.close()


def _conv(cli: gd.Cli, run: str) -> str:
    with _board(cli) as conn:
        (conv,) = conn.execute("SELECT conv_id FROM chat_ledger WHERE run_id = ?",
                               (run,)).fetchone()
    return str(conv)


def _notes(cli: gd.Cli, key: str) -> dict[str, str]:
    """``statement -> artifact id`` of the project's notes."""
    with _board(cli) as conn:
        return {str(st): artifact_id_for(key, str(did)) for did, st in conn.execute(
            "SELECT decision_id, statement FROM decision_records WHERE project_key = ?", (key,))}


def _docs(root: Path, kind: str = "knowledge_doc") -> dict[str, str]:
    """``project key -> bodies`` the destination holds."""
    path = root / "kb.sqlite"
    if not path.exists():
        return {}
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as kb:
        found: dict[str, str] = {}
        for key, body in kb.execute("SELECT project_key, body FROM documents WHERE kind = ?",
                                    (kind,)):
            found[str(key)] = found.get(str(key), "") + str(body)
        return found


def _views(cli: gd.Cli, root: Path, key: str) -> dict[str, str]:
    found = cli("search", "--browse", "--project", key, "--limit", "10")["results"]
    report = cli("report", "--full")
    html = Path(report["files"]["html"]).read_text(encoding="utf-8")
    return {"browse": json.dumps([r for r in found if r["kind"] == "knowledge_doc"]),
            "report": json.dumps(report) + html, "copies": _docs(root).get(key, "")}


def _sync(cli: gd.Cli, *args: str) -> dict[str, Any]:
    _code, payload = cli.raw("sync", *args)
    return payload.get("data", payload)


def _green(cli: gd.Cli, *runs: str) -> None:
    for run in runs:
        out = cli("verify", "--run", run, "--level", "all")
        assert out["ok"] and len(out["invariants"]) == 18, out
    assert cli("replay", "--verify")["ok"]


def _rows(cli: gd.Cli, aid: str) -> list[tuple[str, str, str | None]]:
    with _board(cli) as conn:
        return [(str(op), str(state), err) for op, state, err in conn.execute(
            "SELECT op, state, last_error FROM sink_outbox WHERE artifact_id = ? "
            "ORDER BY outbox_id", (aid,))]


def _tree(root: Path) -> dict[str, str]:
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(root.rglob("*")) if p.is_file() and not p.name.endswith("-shm")
            and not (p.name.endswith("-wal") and p.stat().st_size == 0)}


def _opens(cli: gd.Cli, key: str, run: str, conv: str, turn: int) -> bool:
    """The independent sentence of ``turn`` opens live and as the run froze it."""
    ref = SpanRef.from_text(conv, turn, turn, MSG, len(QUOTE) + 1, len(MSG)).format()
    return all(OTHER in json.dumps(cli.raw("show", ref, "--project", key, *extra)[1])
               for extra in ((), ("--run", run)))


def _overlap_stats(out: dict[str, Any]) -> dict[str, int]:
    return {k: n for k, n in out["applied"].items() if k.startswith("overlap") and n}


def _edited_chat(root: Path, cli: gd.Cli, second: str, *, sync: bool
                 ) -> tuple[str, str, str, Path, dict[str, str]]:
    """QUOTE noted at the original, ``second`` at the repeat; then the original edited.

    Returns ``(run, project key, conversation, folder, notes)``.
    """
    folder = _session(root, 1, "lagoon", [("user", MSG), ("assistant", REPLY), ("user", MSG)])
    run = _run(cli, folder, [(QUOTE, 0, "src/cache.py"), (second, 2, "src/cellar.py")])
    key = project_key_for_path(str(root / "lagoon"))
    assert key is not None
    if sync:
        assert _sync(cli)["ok"]
    _edit(folder, 0)
    cli("plan-run", "--root", str(folder))  # a later import: only the pin repeats it now
    return run, key, _conv(cli, run), folder, _notes(cli, key)


# -- an edited original ---------------------------------------------------------------------
@pytest.mark.parametrize("queued", [False, True], ids=["delivered", "queued"])
@pytest.mark.parametrize("second", [MSG, OTHER], ids=["containing", "independent"])
def test_an_edited_original_still_withdraws_its_passage_from_a_note_on_the_repeat(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, queued: bool, second: str) -> None:
    cli = _cli(tmp_path)
    run, key, conv, _folder, notes = _edited_chat(tmp_path, cli, second, sync=not queued)
    quote, longer = notes[QUOTE], notes[second]
    overlapping = second == MSG
    before = _views(cli, tmp_path, key)
    assert "redwood" in before["report"] and "marine" in before["report"]
    assert ("marine" in before["copies"]) is not queued  # the edit alone withdraws nothing
    state = tmp_path / "state"
    tree = _tree(state)
    dry = cli("suppress", "--ids", quote, "--reason", "TIER0_COMPLIANCE", "--dry-run")
    assert dry["overlapping_copies"] == int(overlapping) and dry["applied"] == {}, dry
    assert _tree(state) == tree  # a dry run writes nothing
    proofs: list[str] = []
    real = wr.prove

    def counted(*args: Any, **kwargs: Any) -> wr.Repeats:
        proofs.append(str(args[2]))
        return real(*args, **kwargs)

    monkeypatch.setattr(wr, "prove", counted)
    out = cli("suppress", "--ids", quote, "--reason", "TIER0_COMPLIANCE")
    assert out["overlapping_copies"] == int(overlapping), out
    assert proofs == [conv]  # the request's chat, proven once
    proofs.clear()
    assert _sync(cli)["ok"]
    assert set(proofs) <= {conv} and len(proofs) <= 1  # one proof per sync view
    monkeypatch.setattr(wr, "prove", real)
    after = _views(cli, tmp_path, key)
    for view, body in after.items():
        assert "redwood" not in body, view
        assert ("marine" in body) is not overlapping, view
    rows = _rows(cli, longer)
    if overlapping and queued:  # never sent: cancelled on the suppression's own path
        assert rows == [("UPSERT", "RETRACTED", f"cancelled: {OVERLAP}")]
    elif overlapping:  # delivered: one retract reusing the write, then the copy is gone
        assert [(op, st) for op, st, _e in rows] == [("UPSERT", "RETRACTED"),
                                                     ("RETRACT", "COMMITTED")]
    else:
        assert [(op, st) for op, st, _e in rows] == [("UPSERT", "COMMITTED")]
    with _board(cli) as conn:  # no tombstone of its own: the original stays authoritative
        assert conn.execute("SELECT status FROM artifacts WHERE artifact_id = ?",
                            (longer,)).fetchone()[0] == "VERIFIED"
        assert not conn.execute("SELECT 1 FROM artifact_suppressions WHERE target_id = ?",
                                (longer,)).fetchall()
    for turn in (0, 2):
        assert _opens(cli, key, run, conv, turn)
    again = cli("suppress", "--ids", quote, "--reason", "TIER0_COMPLIANCE")
    assert not _overlap_stats(again), again
    assert _sync(cli)["retracted"] == 0
    _green(cli, run)


# -- a range withdrawal of a later repeat ----------------------------------------------------
@pytest.mark.parametrize("edited", [False, True], ids=["unedited", "edited"])
def test_a_range_withdrawal_of_a_later_repeat_retires_the_delivered_copy(
        tmp_path: Path, edited: bool) -> None:
    cli = _cli(tmp_path)
    alpha = _session(tmp_path, 1, "alpha", [("user", SETTING), ("assistant", REPLY),
                                            ("user", SETTING)])
    first = _run(cli, alpha, [(SETTING, 0, "src/cache.py")])
    beta = _session(tmp_path, 2, "beta", [("user", SETTING), ("assistant", REPLY)])
    second = _run(cli, beta, [(SETTING, 0, "src/cache.py")])
    assert _sync(cli)["ok"]
    key, other = (project_key_for_path(str(tmp_path / p)) for p in ("alpha", "beta"))
    assert key is not None and other is not None
    conv = _conv(cli, first)
    if edited:  # the repeat changed before the withdrawal: the run's pin still holds it
        _edit(alpha, 2)
        cli("plan-run", "--root", str(alpha))
    assert set(_docs(tmp_path)) == {key, other}
    reply = cli("suppress", "--evidence", f"{conv}:1-1", "--reason", "TIER0_COMPLIANCE",
                "--dry-run")
    assert reply["overlapping_copies"] == 0  # the reply repeats nothing
    state = tmp_path / "state"
    tree = _tree(state)
    args = ("suppress", "--evidence", f"{conv}:2-2", "--reason", "TIER0_COMPLIANCE")
    dry = cli(*args, "--dry-run")
    assert dry["overlapping_copies"] == 1 and dry["applied"] == {}
    assert _tree(state) == tree
    out = cli(*args)
    assert out["overlapping_copies"] == 1
    assert _overlap_stats(out) == RETIRED
    synced = _sync(cli, "--retry")
    assert synced["ok"] and synced["retracted"] == 1, synced
    assert set(_docs(tmp_path)) == {other}  # the same words in another project stay
    assert not json.loads(_views(cli, tmp_path, key)["browse"])
    again = cli(*args)
    assert not _overlap_stats(again) and again["overlapping_copies"] == 0
    assert _sync(cli, "--retry")["retracted"] == 0 and set(_docs(tmp_path)) == {other}
    _green(cli, first, second)


def test_a_never_sent_repeat_stays_queued_and_an_interrupted_one_is_retracted(
        tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    alpha = _session(tmp_path, 1, "alpha", [("user", SETTING), ("assistant", REPLY),
                                            ("user", SETTING)])
    run = _run(cli, alpha, [(SETTING, 0, "src/cache.py")])
    key = project_key_for_path(str(tmp_path / "alpha"))
    assert key is not None
    conv, note = _conv(cli, run), _notes(cli, key)[SETTING]
    args = ("suppress", "--evidence", f"{conv}:2-2", "--reason", "TIER0_COMPLIANCE")
    assert cli(*args)["overlapping_copies"] == 0  # nothing can be at a destination yet
    assert [(op, st) for op, st, _e in _rows(cli, note)] == [("UPSERT", "PENDING")]
    held = _sync(cli)
    (item,) = [i for i in held["items"] if i["artifact_id"] == note]
    assert item["outcome"] == "blocked" and item["error"]["details"] == HELD
    assert not held["ok"] and key not in _docs(tmp_path)
    with _board(cli) as conn:  # a sync that crashed while writing the note
        (oid,) = conn.execute("SELECT outbox_id FROM sink_outbox WHERE artifact_id = ? "
                              "AND op = 'UPSERT'", (note,)).fetchone()
        assert outbox.claim_item(conn, int(oid)) is not None
        with immediate(conn):
            conn.execute("UPDATE sink_outbox SET updated_at = '2026-01-01T00:00:00.000000Z' "
                         "WHERE outbox_id = ?", (oid,))
    out = cli(*args)
    assert out["overlapping_copies"] == 1 and _overlap_stats(out) == RETIRED
    assert [op for op, _s, _e in _rows(cli, note)] == ["UPSERT", "RETRACT"]
    synced = _sync(cli, "--retry", "--run", run)
    assert synced["ok"], synced
    assert key not in _docs(tmp_path)
    _green(cli, run)


def test_a_withdrawal_written_without_suppress_is_no_request_to_clean_a_destination(
        tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    alpha = _session(tmp_path, 1, "alpha", [("user", SETTING), ("assistant", REPLY),
                                            ("user", SETTING), ("assistant", "Done."),
                                            ("user", ARCHIVE)])
    run = _run(cli, alpha, [(SETTING, 0, "src/cache.py"), (ARCHIVE, 4, "src/archive.py")])
    key = project_key_for_path(str(tmp_path / "alpha"))
    assert key is not None
    assert _sync(cli)["ok"]
    conv, notes = _conv(cli, run), _notes(cli, key)
    with _board(cli) as conn, immediate(conn):  # what an earlier build or a direct caller wrote
        assert record_evidence(conn, conv, 2, 2, reason="TIER0_COMPLIANCE")
    assert "connection pool" not in _views(cli, tmp_path, key)["browse"]  # readers withhold it
    # Another request in the same chat retires only what it withdraws itself.
    out = cli("suppress", "--ids", notes[ARCHIVE], "--reason", "OPERATOR_RETRACT")
    assert out["overlapping_copies"] == 0 and not _overlap_stats(out)
    assert [(op, st) for op, st, _e in _rows(cli, notes[SETTING])] == [("UPSERT", "COMMITTED")]
    assert _sync(cli)["ok"] and "connection pool" in _docs(tmp_path)[key]
    # The owner's explicit request for that range retires the copy.
    done = cli("suppress", "--evidence", f"{conv}:2-2", "--reason", "TIER0_COMPLIANCE")
    assert done["overlapping_copies"] == 1 and _overlap_stats(done) == RETIRED
    assert _sync(cli)["ok"] and key not in _docs(tmp_path)
    _green(cli, run)


# -- limits: no projection, a damaged pin, --no-cascade ---------------------------------------
def test_without_a_projection_the_request_applies_and_a_repeat_later_retires_the_copy(
        tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    run, key, _conv_id, _folder, notes = _edited_chat(tmp_path, cli, MSG, sync=True)
    proj = tmp_path / "state" / "projection.sqlite"
    moved = [(p, tmp_path / f"aside{p.name[len(proj.name):]}")
             for p in (proj, proj.with_name(proj.name + "-wal"), proj.with_name(proj.name + "-shm"))
             if p.exists()]
    for src, dst in moved:
        src.rename(dst)
    out = cli("suppress", "--ids", notes[QUOTE], "--reason", "TIER0_COMPLIANCE")
    assert out["applied"]["decisions_suppressed"] == 1 and out["applied"]["retracts_enqueued"]
    assert out["overlapping_copies"] == 0  # only the run's pin proves the repeat
    for src, dst in moved:
        dst.rename(src)
    assert "marine" in _docs(tmp_path)[key]  # still at the destination ...
    assert "marine" not in _views(cli, tmp_path, key)["browse"]  # ... and withheld by readers
    done = cli("suppress", "--ids", notes[QUOTE], "--reason", "TIER0_COMPLIANCE")
    assert done["overlapping_copies"] == 1 and _overlap_stats(done) == RETIRED
    assert _sync(cli)["ok"] and key not in _docs(tmp_path)
    _green(cli, run)


def test_a_damaged_pin_holds_the_chat_but_is_no_proof_to_remove_a_copy(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    run, key, conv, _folder, notes = _edited_chat(tmp_path, cli, MSG, sync=True)
    with _board(cli) as conn:
        (pin,) = conn.execute("SELECT pin_hash FROM run_evidence_pins WHERE run_id = ? "
                              "AND conv_id = ?", (run, conv)).fetchone()
    with contextlib.closing(sqlite3.connect(tmp_path / "state" / "projection.sqlite")) as db:
        db.execute("UPDATE projection_evidence_turns SET turn_json = replace(turn_json, "
                   "'cache configuration', 'cache layout') WHERE pin_hash = ? "
                   "AND turn_index = 1", (str(pin),))
        db.commit()
    out = cli("suppress", "--ids", notes[QUOTE], "--reason", "TIER0_COMPLIANCE")
    assert out["overlapping_copies"] == 0 and not _overlap_stats(out)
    assert [(op, st) for op, st, _e in _rows(cli, notes[MSG])] == [("UPSERT", "COMMITTED")]
    assert "marine" not in _views(cli, tmp_path, key)["browse"]  # withheld: cannot be proven


def test_no_cascade_leaves_an_overlapping_memory_map_alone(tmp_path: Path) -> None:
    cli = _cli(tmp_path)
    folder = _session(tmp_path, 1, "lagoon", [
        ("user", ARCHIVE), ("assistant", "Noted."), ("user", MSG), ("assistant", REPLY),
        ("user", MSG), ("assistant", "Done.")])
    episodes = [
        {"turn_start": 0, "turn_end": 1, "intent": "Rotate the archive", "gist": ARCHIVE,
         "outcome": "resolved"},
        {"turn_start": 2, "turn_end": 3, "intent": "Set the cache timeout", "outcome": "resolved"},
        {"turn_start": 4, "turn_end": 5, "intent": "Repeat the request", "gist": MSG,
         "outcome": "resolved"}]
    run = _run(cli, folder, [(QUOTE, 2, "src/cache.py"), (MSG, 4, "src/cellar.py")], episodes)
    key = project_key_for_path(str(tmp_path / "lagoon"))
    assert key is not None
    assert _sync(cli)["ok"]
    _edit(folder, 2)
    cli("plan-run", "--root", str(folder))
    notes = _notes(cli, key)
    with _board(cli) as conn:
        (mapped,) = conn.execute("SELECT artifact_id FROM artifacts WHERE kind = 'memory_map' "
                                 "AND project_key = ?", (key,)).fetchone()
        assert SuppressionIndex.load(conn).empty
    out = cli("suppress", "--ids", notes[QUOTE], "--reason", "TIER0_COMPLIANCE", "--no-cascade")
    assert out["cascaded_memory_maps"] == 0 and out["overlapping_copies"] == 1
    assert [(op, st) for op, st, _e in _rows(cli, str(mapped))] == [("UPSERT", "COMMITTED")]
    assert _sync(cli)["ok"]
    assert "marine" not in _docs(tmp_path).get(key, "")  # the longer note left the store
    assert "marine" in _docs(tmp_path, "memory_map")[key]  # the map kept its delivery
    _green(cli, run)
