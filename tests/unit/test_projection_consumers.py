"""Work and session analysis use a projected turn only while the board records that event.

Synthetic sessions only. ``projection.sqlite`` can keep text that the board no longer
records at a position (an interrupted reclassification or an inconsistent restore) while
the event id, revision and position stay the same. Such text never reaches a worker, by the
pull claim, at submit or on the direct runner, and a chat with any disagreement is withheld
whole while its packed neighbours are served. Session analysis keeps every turn it can still
prove, with true turn numbers, and drops withdrawn or unproven turns together with every
episode, annotation and friction pattern built on them. Hand-built legacy boards keep working.
"""

from __future__ import annotations

import contextlib
import io
import json
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import interventions as iv
from aitopsy.board import suppressions as sup
from aitopsy.board.connection import immediate
from aitopsy.board.migrate import open_board
from aitopsy.cli import run as cli_run
from aitopsy.config import AitopsyConfig, config_from_mapping
from aitopsy.domain.backend import InferenceRequest, InferenceResponse
from aitopsy.domain.evidence import SpanRef
from aitopsy.domain.policy import PrivacyLane
from aitopsy.domain.utilization import DetectorId, FrictionEvent
from aitopsy.errors import InvariantError
from aitopsy.evidence import open_projection
from aitopsy.evidence import projection_history as history
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.paths import AppPaths, resolve_paths
from aitopsy.pipeline import (
    claim_work,
    execute_run,
    parse_data_block,
    plan_run,
    submit_work,
    triage,
    withdrawal,
)
from aitopsy.pipeline.ingest import open_run_projection, projection_path
from aitopsy.pipeline.suppress import SuppressRequest, suppress
from aitopsy.utilization.board_sessions import load_board_sessions
from aitopsy.utilization.observation_loop import _load_session
from aitopsy.utilization.observation_match import pattern_hash, payload_pattern
from aitopsy.utilization.tier1_bridge import fuse_tier1_events

SUN = "Retain the sunflower export as plain text in src/sunflower.py for the weekly shop report."
NUT = "Use src/nutshell.py for assembling the annual vendor tax summaries before distribution."
MAR = "Keep the mariner documentation in src/mariner.py concise for the next release."
KITE = "Publish the kite rotation schedule from src/kite.py after the Friday review."
STALE = "Store the lanternfish ledger in src/lanternfish.py beside the weekly shop report."
ECHO = f"Noted, you asked me to {SUN[0].lower()}{SUN[1:]} I will do that."
FACTS = {"sunflower": SUN, "nutshell": NUT, "mariner": MAR, "kite": KITE}
SUN_GRAM = " ".join(SUN.split()[2:10]).lower()  # any 8 consecutive withdrawn words
PULL = {"inference": {"mode": "work_pull", "worker_lane": "local_only"}}
MISMATCH = "airlock: projection_mismatch"
Turn = tuple[str, str] | tuple[str, str, str]


def _sid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aitopsy-projection-consumers-{name}"))


def _session(home: Path, name: str, cwd: Path, turns: list[Turn], minute: int = 3) -> None:
    cwd.mkdir(parents=True, exist_ok=True)
    folder = home / ".claude" / "projects" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, turn in enumerate(turns):
        role, text = turn[0], turn[1]
        stamp = turn[2] if len(turn) > 2 else f"2026-03-19T13:{minute:02d}:{i:02d}Z"
        rows.append({"uuid": f"{name}-{i}", "sessionId": _sid(name), "cwd": str(cwd),
                     "type": role, "timestamp": stamp,
                     "message": {"role": role, "content": text}})
    (folder / f"{_sid(name)}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _plant(root: Path, alpha: list[Turn] | None = None) -> Path:
    home, work = root / "home", root / "fixture-repo"
    _session(home, "alpha", work, alpha or [("user", SUN), ("user", NUT)])
    _session(home, "beta", work, [("user", MAR)], minute=4)
    return home


@pytest.fixture()
def env(tmp_path: Path) -> Any:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    conn = open_board(paths.board_path)
    yield conn, paths, tmp_path
    conn.close()


def _conv(conn: sqlite3.Connection, name: str) -> str:
    return str(conn.execute("SELECT conv_id FROM conversations WHERE native_id = ?",
                            (_sid(name),)).fetchone()[0])


def _segment(conn: sqlite3.Connection, run_id: str, conv: str, idx: int = 0) -> sqlite3.Row:
    return conn.execute("SELECT * FROM segment_ledger WHERE run_id = ? AND conv_id = ? "
                        "AND segment_idx = ?", (run_id, conv, idx)).fetchone()


def _withdraw(conn: sqlite3.Connection, *ranges: str) -> None:
    suppress(conn, SuppressRequest(ranges=list(ranges), reason="PROJECT_STOPPED"))


def _rewrite(paths: AppPaths, conv: str, turn: int, **columns: Any) -> None:
    """Change projected columns in place: the board keeps its event at that position."""
    if "text" in columns:  # a consistent-looking pointer for the new text, as a writer makes
        text = str(columns["text"])
        columns["span_ref"] = SpanRef.from_text(conv, turn, turn, text, 0, len(text)).format()
    sets = ", ".join(f"{name} = ?" for name in columns)
    with contextlib.closing(sqlite3.connect(projection_path(paths))) as db:
        db.execute(f"UPDATE projection_turns SET {sets} WHERE conv_id = ? AND turn_index = ?",
                   (*columns.values(), conv, turn))
        db.commit()


def _data(lease: dict[str, Any]) -> dict[str, Any]:
    return parse_data_block(lease["messages"][-1]["content"])


def _submission(data: dict[str, Any]) -> dict[str, Any]:
    """An honest worker: one grounded candidate per planted fact it was shown."""
    out = []
    for unit in data["units"]:
        tail = unit["tail_challenge"]["turn"]
        first = next(r["text"] for r in unit["turns"] if r["turn"] == tail)
        cands = [{"quote_turn": r["turn"], "quote": fact, "claim": fact, "anchors": [name],
                  "kind": "knowledge_doc"}
                 for r in unit["turns"] if r.get("quotable")
                 for name, fact in FACTS.items() if fact in r["text"]]
        disp: dict[str, Any] = {
            "unit": unit["unit"],
            "tail_receipt": {"turn": tail, "first_words": " ".join(first.split()[:8])},
            "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                          "intent": "Review the reports", "outcome": "unknown"}],
        }
        if cands:
            disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=cands)
        else:
            disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                        gist_terms=unit["tail_challenge"]["gist_hints"][:3])
        out.append(disp)
    return {"schema": "map.v1", "dispositions": out}


def _drain(conn: sqlite3.Connection, paths: AppPaths, cfg: AitopsyConfig, run_id: str) -> str:
    """Claim and honestly answer every pack; returns every lease the worker saw."""
    seen: list[str] = []
    for _ in range(20):
        lease = claim_work(conn, paths, cfg, worker_id="w", run_id=run_id)
        if lease is None:
            return "\n".join(seen).lower()
        seen.append(json.dumps(lease))
        ack = submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                          submission=_submission(_data(lease)))
        assert ack["accepted"], ack
    raise AssertionError("queue never drained")


def _claims(conn: sqlite3.Connection) -> list[str]:
    return sorted(str(r[0]) for r in conn.execute("SELECT claim FROM candidates"))


# -- work: pull claim, submit and the direct runner -----------------------------------
def test_pull_claim_withholds_a_chat_whose_text_changed_and_serves_its_packed_neighbour(
        env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    plan = plan_run(conn, paths, cfg, roots=[_plant(root)])
    run_id = plan["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    packs = [json.loads(r[0]) for r in conn.execute(
        "SELECT units_json FROM work_packs WHERE run_id = ?", (run_id,))]
    assert len(packs) == 1 and {u[0] for u in packs[0]} == {alpha, beta}  # packed together
    _withdraw(conn, f"{alpha}:0-0")
    _rewrite(paths, alpha, 1, text=STALE)  # same event, revision and position
    seen = _drain(conn, paths, cfg, run_id)
    assert "lanternfish" not in seen and "sunflower" not in seen and "nutshell" not in seen
    assert "mariner" in seen and alpha.lower() not in seen
    seg = _segment(conn, run_id, alpha)
    assert (seg["state"], seg["reason"]) == ("EXCLUDED_PRIVATE_DEFERRED", MISMATCH)
    assert _segment(conn, run_id, beta)["state"] == "MAPPED_SIGNAL"
    assert _claims(conn) == [MAR]
    attempts = conn.execute("SELECT attempts FROM work_packs WHERE run_id = ? AND state = 'DONE'",
                            (run_id,)).fetchall()
    assert [r[0] for r in attempts] == [1]  # the interrupted claim cost the neighbour nothing


def _cli(root: Path, *args: str) -> dict[str, Any]:
    out = io.StringIO()
    argv = ["--json", "--state-dir", str(root / "state"), "--config", str(root / "config.toml"),
            *args]
    with contextlib.redirect_stderr(io.StringIO()):
        code = cli_run(argv, out=out)
    reply = json.loads(out.getvalue())
    assert code == 0, reply
    return reply["data"]


def test_cli_claim_never_serves_withdrawn_text_that_moved_inside_the_projection(
        tmp_path: Path) -> None:
    (tmp_path / "config.toml").write_text(
        '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n', encoding="utf-8")
    home = _plant(tmp_path)
    run_id = _cli(tmp_path, "plan-run", "--root", str(home))["plan_id"]
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "config.toml", env={})
    with contextlib.closing(sqlite3.connect(paths.board_path)) as db:
        alpha = str(db.execute("SELECT conv_id FROM conversations WHERE native_id = ?",
                               (_sid("alpha"),)).fetchone()[0])
    _cli(tmp_path, "suppress", "--evidence", f"{alpha}:0-0", "--reason", "PROJECT_STOPPED")
    # Both positions changed in the projection; the board keeps its labels and withdrawal.
    _rewrite(paths, alpha, 0, text=NUT)
    _rewrite(paths, alpha, 1, text=SUN)
    seen = []
    for _ in range(5):
        lease = _cli(tmp_path, "work", "claim", "--worker", "w", "--run", run_id)["lease"]
        if not lease:
            break
        seen.append(json.dumps(lease).lower())
    assert seen and "mariner" in "".join(seen)
    assert not any("sunflower" in s or "nutshell" in s for s in seen)


def _insert_extra(paths: AppPaths, conv: str) -> None:
    with contextlib.closing(sqlite3.connect(projection_path(paths))) as db:
        db.execute(
            "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
            "message_kind, span_ref, project_id, privacy_lane, source_revision, policy_version, "
            "text) SELECT 'ev-extra', conv_id, 2, author_kind, message_kind, span_ref, "
            "project_id, privacy_lane, source_revision, policy_version, ? FROM projection_turns "
            "WHERE conv_id = ? AND turn_index = 1", (STALE, conv))
        db.commit()


@pytest.mark.parametrize("change", ["event_id", "missing", "extra", "author", "kind", "project"])
def test_any_disagreement_with_the_board_withholds_the_chat(env: Any, change: str) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root)])["run_id"]
    alpha = _conv(conn, "alpha")
    if change == "event_id":
        _rewrite(paths, alpha, 1, event_id="ev-other")
    elif change == "missing":
        with contextlib.closing(sqlite3.connect(projection_path(paths))) as db:
            db.execute("DELETE FROM projection_turns WHERE conv_id = ? AND turn_index = 1",
                       (alpha,))
            db.commit()
    elif change == "extra":  # a row beyond the chat's frozen segment, outside the unit
        _insert_extra(paths, alpha)
    else:  # the board was relabelled; the projection still carries the old labels
        sql = {"author": "UPDATE events SET author_kind = 'assistant' WHERE conv_id = ? "
                         "AND turn_index = 1",
               "kind": "UPDATE events SET message_kind = 'thinking' WHERE conv_id = ? "
                       "AND turn_index = 1",
               "project": "UPDATE conversations SET project_key = 'harbor-0123abcd' "
                          "WHERE conv_id = ?"}[change]
        with immediate(conn):
            conn.execute(sql, (alpha,))
    seen = _drain(conn, paths, cfg, run_id)
    assert "mariner" in seen and alpha.lower() not in seen
    assert "sunflower" not in seen and "nutshell" not in seen and "lanternfish" not in seen
    seg = _segment(conn, run_id, alpha)
    assert (seg["state"], seg["reason"]) == ("EXCLUDED_PRIVATE_DEFERRED", MISMATCH)


ECHO_CHAT: list[Turn] = [("user", SUN), ("assistant", "Sure, noted."), ("user", NUT),
                         ("assistant", ECHO)]
SEGMENTED = {**PULL, "sources": {"segment_turns": 2}}


def test_a_stale_withdrawn_turn_in_another_segment_withholds_the_echo_reader(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(SEGMENTED)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root, ECHO_CHAT)])["run_id"]
    alpha = _conv(conn, "alpha")
    _withdraw(conn, f"{alpha}:0-0")
    # The withdrawn turn's projected text is stale, so its echo in segment 1 is unprovable.
    _rewrite(paths, alpha, 0, text=STALE)
    seen = _drain(conn, paths, cfg, run_id)
    assert SUN_GRAM not in seen and "lanternfish" not in seen and "mariner" in seen
    for idx in (0, 1):
        seg = _segment(conn, run_id, alpha, idx)
        assert (seg["state"], seg["reason"]) == ("EXCLUDED_PRIVATE_DEFERRED", MISMATCH)


def test_echo_fingerprints_cached_from_a_stale_projection_are_never_reused(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(SEGMENTED)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root, ECHO_CHAT)])["run_id"]
    alpha = _conv(conn, "alpha")
    _withdraw(conn, f"{alpha}:0-0")
    _rewrite(paths, alpha, 0, text=STALE)
    proj = open_run_projection(paths)
    try:  # an earlier reader fingerprinted the stale text under the same revision
        rows = withdrawal.projection_rows(proj, alpha, 2, 3)
        stale = withdrawal.withheld_turns(conn, proj, alpha, rows,
                                          revision=withdrawal.revision_of(conn, alpha))
        assert 3 not in stale.turns
    finally:
        proj.close()
    _rewrite(paths, alpha, 0, text=SUN)  # consistent again
    seen = _drain(conn, paths, cfg, run_id)
    assert SUN_GRAM not in seen and "sunflower" not in seen
    assert "nutshell" in seen and "sure, noted." in seen and "mariner" in seen
    assert _segment(conn, run_id, alpha, 1)["state"] == "MAPPED_SIGNAL"


def test_a_mismatch_found_at_submit_saves_nothing_and_reissues_the_neighbour(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root)])["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    lease = claim_work(conn, paths, cfg, worker_id="w", run_id=run_id)
    assert "nutshell" in json.dumps(lease).lower()  # rendered while still consistent
    _rewrite(paths, alpha, 1, text=STALE)
    ack = submit_work(conn, paths, cfg, lease_id=lease["lease_id"],
                      submission=_submission(_data(lease)))
    assert ack["accepted"] is False and ack["candidates"] == 0
    assert ack["withdrawn"]["reissued_units"] == 1
    assert conn.execute("SELECT COUNT(*) FROM candidates").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM episode_annotations").fetchone()[0] == 0
    seg = _segment(conn, run_id, alpha)
    assert (seg["state"], seg["reason"]) == ("EXCLUDED_PRIVATE_DEFERRED", MISMATCH)
    assert _segment(conn, run_id, beta)["state"] == "PENDING"
    seen = _drain(conn, paths, cfg, run_id)
    assert "mariner" in seen and "lanternfish" not in seen and alpha.lower() not in seen
    assert _claims(conn) == [MAR]


class _Recorder:
    backend_id = "direct-stub"
    lane = PrivacyLane.LOCAL_ONLY
    context_window = 200_000

    def __init__(self) -> None:
        self.prompts: list[str] = []

    def complete(self, request: InferenceRequest) -> InferenceResponse:
        if request.response_schema == "audit.v1":
            return InferenceResponse(request.cache_key, {"missed": False, "reason": "clean"})
        if request.response_schema != "map.v1":  # bogus fold -> deterministic fallback
            return InferenceResponse(request.cache_key, {"schema": "fold.v1", "ops": "bogus"})
        self.prompts.append(request.messages[1]["content"])
        return InferenceResponse(request.cache_key,
                                 _submission(parse_data_block(request.messages[1]["content"])))


def test_direct_runner_never_prompts_text_the_board_does_not_record(env: Any) -> None:
    conn, paths, root = env
    cfg = AitopsyConfig()
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root)])["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    _rewrite(paths, alpha, 1, text=STALE)  # no withdrawal: settled by the runner's own claim
    backend = _Recorder()
    out = execute_run(conn, paths, cfg, plan_id=run_id, backend=backend)
    prompts = "\n".join(backend.prompts).lower()
    assert "mariner" in prompts and "lanternfish" not in prompts and "nutshell" not in prompts
    assert alpha.lower() not in prompts and beta.lower() in prompts
    seg = _segment(conn, run_id, alpha)
    assert (seg["state"], seg["reason"]) == ("EXCLUDED_PRIVATE_DEFERRED", MISMATCH)
    assert out["map"]["deferred_units"] == 1 and _claims(conn) == [MAR]


def test_a_kept_verdict_never_outlives_a_change_to_either_store(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping({**PULL, "sources": {"segment_turns": 1}})
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root)])["run_id"]
    alpha = _conv(conn, "alpha")
    proj = open_run_projection(paths)
    try:  # the same two connections throughout: only the stamps can tell the states apart
        assert [t[0] for t in triage.load_view(conn, proj, run_id, alpha, 0).turns] == [0]
        assert [t[0] for t in triage.load_view(conn, proj, run_id, alpha, 1).turns] == [1]
        _rewrite(paths, alpha, 1, text=STALE)  # another connection commits to the projection
        for idx in (0, 1):  # segment 0 is withheld too: its chat is no longer proven
            with pytest.raises(triage.UnprovenUnit):
                triage.load_view(conn, proj, run_id, alpha, idx)
        _rewrite(paths, alpha, 1, text=NUT)
        assert [t[0] for t in triage.load_view(conn, proj, run_id, alpha, 1).turns] == [1]
        with immediate(conn):  # this board connection relabels a turn itself
            conn.execute("UPDATE events SET author_kind = 'assistant' WHERE conv_id = ? "
                         "AND turn_index = 0", (alpha,))
        with pytest.raises(triage.UnprovenUnit):
            triage.load_view(conn, proj, run_id, alpha, 1)
    finally:
        proj.close()


@pytest.mark.parametrize("writer", ["board", "projection"])
@pytest.mark.parametrize("nested", [False, True])
def test_rolled_back_repair_cannot_authorize_stale_text(
    env: Any, writer: str, nested: bool,
) -> None:
    conn, paths, root = env
    run_id = plan_run(conn, paths, config_from_mapping(PULL), roots=[_plant(root)])["run_id"]
    alpha = _conv(conn, "alpha")
    _rewrite(paths, alpha, 1, text=STALE)
    with contextlib.closing(open_projection(projection_path(paths))) as proj:
        db = conn if writer == "board" else proj
        db.execute("BEGIN")
        if nested:
            db.execute("SAVEPOINT repair")
        if writer == "board":
            db.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = 1",
                       (text_digest(STALE), alpha))
        else:
            db.execute("UPDATE projection_turns SET text = ? WHERE conv_id = ? AND turn_index = 1",
                       (NUT, alpha))
        assert triage.load_view(conn, proj, run_id, alpha, 0).turns
        changes = db.total_changes
        db.execute("ROLLBACK TO repair" if nested else "ROLLBACK")
        assert db.total_changes == changes
        with pytest.raises(triage.UnprovenUnit):
            triage.load_view(conn, proj, run_id, alpha, 0)
        if nested:
            db.rollback()
            with pytest.raises(triage.UnprovenUnit):
                triage.load_view(conn, proj, run_id, alpha, 0)


def test_a_revision_drift_is_still_deferred_as_drift(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root)])["run_id"]
    alpha = _conv(conn, "alpha")
    for turn in (0, 1):  # a re-import moved the rows on; the text changed with it
        _rewrite(paths, alpha, turn, source_revision="snap-later")
    _rewrite(paths, alpha, 1, text=STALE, source_revision="snap-later")
    assert claim_work(conn, paths, cfg, worker_id="w", run_id=run_id) is None
    seg = _segment(conn, run_id, alpha)
    assert (seg["state"], seg["reason"]) == ("EXCLUDED_PRIVATE_DEFERRED",
                                             "airlock: pinned_revision")


def test_clean_control_keeps_the_adjacent_turn_and_every_chat(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root)])["run_id"]
    alpha = _conv(conn, "alpha")
    _withdraw(conn, f"{alpha}:0-0")
    seen = _drain(conn, paths, cfg, run_id)
    assert "sunflower" not in seen and "nutshell" in seen and "mariner" in seen
    assert _segment(conn, run_id, alpha)["state"] == "MAPPED_SIGNAL"
    assert _claims(conn) == sorted([MAR, NUT])


def _legacy(events: str | None, rows: list[tuple[Any, ...]] = (),
            snapshot: str | None = "snap-1") -> sqlite3.Connection:
    """A hand-built board: only what an older fixture kept (no migrations, no suppressions)."""
    conn = sqlite3.connect(":memory:")
    conn.executescript(
        "CREATE TABLE conversations (conv_id TEXT PRIMARY KEY, project_key TEXT, "
        "privacy_lane TEXT, snapshot_id TEXT);"
        "CREATE TABLE segment_ledger (run_id TEXT, conv_id TEXT, segment_idx INTEGER, "
        "turn_start INTEGER, turn_end INTEGER, pinned_lane TEXT, pinned_project TEXT, "
        "source_rev TEXT);"
        "INSERT INTO segment_ledger VALUES ('r1', 'c1', 0, 0, 2, NULL, NULL, NULL);")
    conn.execute("INSERT INTO conversations VALUES ('c1', 'proj-a', 'local_only', ?)",
                 (snapshot,))
    if events is not None:
        conn.execute(events)
        for row in rows:
            conn.execute(f"INSERT INTO events VALUES ({','.join('?' * len(row))})", row)
    return conn


def test_hand_built_legacy_boards_without_events_or_digests_keep_working() -> None:
    proj = open_projection(None)
    for turn, text in enumerate((NUT, MAR)):
        ref = SpanRef.from_text("c1", turn, turn, text, 0, len(text)).format()
        proj.execute(
            "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
            "span_ref, project_id, privacy_lane, source_revision, policy_version, text) "
            "VALUES (?, 'c1', ?, 'human_typed', ?, 'proj-a', 'local_only', 'snap-1', 'p', ?)",
            (f"e{turn}", turn, ref, text))

    def turns(board: sqlite3.Connection) -> list[int]:
        return [t[0] for t in triage.load_view(board, proj, "r1", "c1", 0).turns]

    assert turns(_legacy(None)) == [0, 1]  # genuinely no events table: judged as before
    no_hash = ("CREATE TABLE events (event_id TEXT, conv_id TEXT, turn_index INTEGER, "
               "author_kind TEXT, message_kind TEXT)")
    good = [("e0", "c1", 0, "human_typed", "text"), ("e1", "c1", 1, "human_typed", "text")]
    assert turns(_legacy(no_hash, good)) == [0, 1]  # no digest column: id and position
    with pytest.raises(triage.UnprovenUnit):
        turns(_legacy(no_hash, [good[0], ("e9", "c1", 1, "human_typed", "text")]))
    placeholder = ("CREATE TABLE events (event_id TEXT, conv_id TEXT, turn_index INTEGER, "
                   "author_kind TEXT, message_kind TEXT, text_hash TEXT)")
    with pytest.raises(triage.UnprovenUnit):  # a placeholder is no digest: it proves nothing
        turns(_legacy(placeholder, [(*r, "h") for r in good]))
    real = [(*good[0], text_digest(NUT)), (*good[1], text_digest(MAR))]
    assert turns(_legacy(placeholder, real)) == [0, 1]  # the digests the rows really have
    digests = [(*good[0], text_digest(NUT)), (*good[1], text_digest(STALE))]
    with pytest.raises(triage.UnprovenUnit):
        turns(_legacy(placeholder, digests))
    # A conversation the board records neither a snapshot nor an event for was hand-built;
    # an ingested one always has a snapshot, so missing events there withhold the chat.
    assert turns(_legacy(placeholder, [], snapshot=None)) == [0, 1]
    with pytest.raises(triage.UnprovenUnit):
        turns(_legacy(placeholder, []))
    proj.close()


# -- session analysis: raw session reconstruction, observation and Tier-1 -----------------
def _sessions(conn: sqlite3.Connection, paths: AppPaths, run_id: str | None) -> dict[str, Any]:
    proj = open_run_projection(paths)
    try:
        return {s.conv_id: s for s in load_board_sessions(conn, proj, run_id=run_id)}
    finally:
        proj.close()


def test_sessions_drop_a_withdrawn_turn_and_the_episode_built_from_it(env: Any) -> None:
    conn, paths, root = env
    run_id = plan_run(conn, paths, config_from_mapping(PULL), roots=[_plant(root)])["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    assert any("sunflower" in ep.intent.lower()
               for ep in _sessions(conn, paths, run_id)[alpha].episodes)
    _withdraw(conn, f"{alpha}:0-0")
    sessions = _sessions(conn, paths, run_id)
    text = repr(sessions).lower()
    assert "sunflower" not in text and "nutshell" in text and "mariner" in text
    assert [e.turn_index for e in sessions[alpha].events] == [1]
    assert not any(ep.turn_start <= 0 <= ep.turn_end for ep in sessions[alpha].episodes)
    assert sessions[beta].episodes and [e.turn_index for e in sessions[beta].events] == [0]
    assert _sessions(conn, paths, None).keys() == sessions.keys()


SPREAD: list[Turn] = [("user", NUT, "2026-03-19T09:00:00Z"), ("user", MAR, "2026-03-19T11:00:00Z"),
                      ("user", KITE, "2026-03-19T13:00:00Z")]


def test_sessions_keep_proven_turns_with_true_numbers_and_unrelated_episodes(env: Any) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root, SPREAD)])["run_id"]
    alpha = _conv(conn, "alpha")
    before = _sessions(conn, paths, run_id)[alpha]
    assert [(ep.turn_start, ep.turn_end) for ep in before.episodes] == [(0, 0), (1, 1), (2, 2)]
    _rewrite(paths, alpha, 1, text=STALE)  # no withdrawal: the text is simply unproven
    session = _sessions(conn, paths, run_id)[alpha]
    assert [e.turn_index for e in session.events] == [0, 2]
    assert [e.text for e in session.events] == [NUT, KITE]
    assert [(ep.turn_start, ep.turn_end) for ep in session.episodes] == [(0, 0), (2, 2)]
    assert "lanternfish" not in repr(session).lower()
    proj = open_run_projection(paths)
    try:
        loaded = _load_session(conn, alpha, proj)
    finally:
        proj.close()
    assert loaded is not None
    assert [(e["turn_index"], e["text"]) for e in loaded[1]] == [(0, NUT), (2, KITE)]


def test_sessions_withhold_an_echo_and_every_turn_an_unproven_withdrawal_could_hide(
        env: Any) -> None:
    conn, paths, root = env
    chat: list[Turn] = [("user", SUN), ("assistant", ECHO), ("user", NUT)]
    run_id = plan_run(conn, paths, config_from_mapping(PULL), roots=[_plant(root, chat)])["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    _withdraw(conn, f"{alpha}:0-0")
    sessions = _sessions(conn, paths, run_id)
    assert [e.turn_index for e in sessions[alpha].events] == [2]
    assert SUN_GRAM not in repr(sessions).lower() and "nutshell" in repr(sessions).lower()
    # The withdrawn turn's projected text is stale: no echo of it can be ruled out.
    _rewrite(paths, alpha, 0, text=STALE)
    sessions = _sessions(conn, paths, run_id)
    assert alpha not in sessions and beta in sessions
    text = repr(sessions).lower()
    assert SUN_GRAM not in text and "lanternfish" not in text and "mariner" in text


def _friction(conn: sqlite3.Connection, conv: str, turn: int, command: str) -> str:
    payload = {"command": command}
    iv.record_friction(conn, FrictionEvent(
        f"fx-{conv[:6]}-{turn}", DetectorId.D11, conv, 0.8,
        span_ref=SpanRef.from_text(conv, turn, turn, "turn", 0, 4), payload=payload))
    return pattern_hash("D11", payload_pattern(payload))


def test_observation_session_uses_only_proven_turns_and_clean_annotations(env: Any) -> None:
    conn, paths, root = env
    chat: list[Turn] = [("user", NUT), ("user", SUN)]
    run_id = plan_run(conn, paths, config_from_mapping(PULL), roots=[_plant(root, chat)])["run_id"]
    alpha = _conv(conn, "alpha")
    with immediate(conn):
        for turn, intent, outcome, task in ((0, "Assemble the tax summaries", "resolved",
                                             "reporting"),
                                            (1, "Keep the sunflower export", "abandoned",
                                             "sunflower-class")):
            conn.execute(
                "INSERT INTO episode_annotations (run_id, conv_id, segment_idx, turn_start, "
                "turn_end, intent, outcome, task_class) VALUES (?, ?, 0, ?, ?, ?, ?, ?)",
                (run_id, alpha, turn, turn, intent, outcome, task))
    kept = _friction(conn, alpha, 0, "make nutshell")
    dropped = _friction(conn, alpha, 1, "make sunflower")
    _withdraw(conn, f"{alpha}:1-1")
    proj = open_run_projection(paths)
    try:
        loaded = _load_session(conn, alpha, proj)
    finally:
        proj.close()
    assert loaded is not None
    session, events = loaded
    assert (session["outcome"], session["task_class"]) == ("resolved", "reporting")
    assert session["friction_patterns"] == [kept] and dropped not in session["friction_patterns"]
    assert [(e["turn_index"], e["text"]) for e in events] == [(0, NUT)]
    assert "sunflower" not in repr(loaded).lower()


def test_observation_without_projection_drops_withdrawn_metadata(
        board: sqlite3.Connection, run: str) -> None:
    with immediate(board):
        for turn, command in ((0, "make sunflower"), (1, "make nutshell")):
            board.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, text_hash, "
                "meta_json) VALUES (?, 'c2', ?, 'tool_call', 'h', ?)",
                (f"c2-{turn}", turn, json.dumps({"command": command})))
        sup.record_evidence(board, "c2", 0, 0, reason="PROJECT_STOPPED")
    loaded = _load_session(board, "c2", None)
    assert loaded is not None
    assert [e["meta"].get("command") for e in loaded[1]] == ["make nutshell"]
    assert [e["turn_index"] for e in loaded[1]] == [1]
    with immediate(board):  # withdrawn whole after its run completed: never observed again
        sup.record_evidence(board, "c2", reason="PROJECT_STOPPED")
    assert _load_session(board, "c2", None) is None


def _tier1_board(board: sqlite3.Connection) -> sqlite3.Connection:
    """c2 with real digests, two annotations and a rule candidate citing turn 3."""
    proj = open_projection(None)
    rows = [(0, "human_typed", "text", "add retries to the client"),
            (1, "tool_call", "command", "pytest -q"),
            (2, "assistant", "text", "All tests pass now."),
            (3, "human_typed", "text", "it still fails, did you run it?")]
    with immediate(board):
        board.execute("UPDATE conversations SET project_key = 'proj-a' WHERE conv_id = 'c2'")
        for turn, author, kind, text in rows:
            board.execute(
                "INSERT INTO events (event_id, conv_id, turn_index, author_kind, message_kind, "
                "text_hash, meta_json) VALUES (?, 'c2', ?, ?, ?, ?, '{}')",
                (f"c2-{turn}", turn, author, kind, text_digest(text)))
            ref = SpanRef.from_text("c2", turn, turn, text, 0, len(text)).format()
            proj.execute(
                "INSERT INTO projection_turns (event_id, conv_id, turn_index, author_kind, "
                "message_kind, span_ref, project_id, privacy_lane, source_revision, "
                "policy_version, text) VALUES (?, 'c2', ?, ?, ?, ?, 'proj-a', 'local_only', "
                "'r', 'p', ?)", (f"c2-{turn}", turn, author, kind, ref, text))
        for start, end, outcome in ((0, 1, "abandoned"), (3, 3, "abandoned")):
            board.execute(
                "INSERT INTO episode_annotations (run_id, conv_id, segment_idx, turn_start, "
                "turn_end, intent, outcome, task_class, corrections_json) VALUES ('r1', 'c2', "
                "0, ?, ?, 'add retries', ?, 'bugfix', '[\"FALSE_DONE\"]')", (start, end, outcome))
        span = SpanRef.from_text("c2", 3, 3, rows[3][3], 0, 13).format()
        board.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, task_class, correction, project_key, created_at) VALUES "
            "('k1', 'r1', 'c2', 0, 'rule', 'Always run the tests before claiming done.', "
            "'it still fails', ?, 'bugfix', 'RULE_VIOLATION', 'proj-a', 'now')", (span,))
    return proj


def _tier1(board: sqlite3.Connection, proj: sqlite3.Connection, run: str) -> list[Any]:
    sessions = load_board_sessions(board, proj, run_id=run)
    fused = fuse_tier1_events(board, sessions, run_id=run)
    return sorted(((e.payload["record"], e.payload.get("correction"),
                    e.span_ref.turn_start if e.span_ref else None)
                   for e in fused if e.payload.get("source") == "tier1"), key=str)


def test_tier1_records_need_proven_turns_in_the_reconstructed_session(
        board: sqlite3.Connection, run: str) -> None:
    proj = _tier1_board(board)
    control = _tier1(board, proj, run)
    assert ("candidate", "RULE_VIOLATION", 3) in control
    assert {r[1] for r in control if r[0] == "annotation"} == {"FALSE_DONE", "ABANDONED"}
    assert len([r for r in control if r[0] == "annotation"]) == 4  # two annotations, two each
    proj.execute("UPDATE projection_turns SET text = ? WHERE conv_id = 'c2' AND turn_index = 3",
                 (STALE,))
    unproven = _tier1(board, proj, run)
    assert not any(r[0] == "candidate" for r in unproven)  # it cites the unproven turn
    assert len([r for r in unproven if r[0] == "annotation"]) == 2  # only [0, 1] remains
    with immediate(board):
        sup.record_evidence(board, "c2", 1, 1, reason="PROJECT_STOPPED")
    assert _tier1(board, proj, run) == []
    proj.close()


# -- a stored digest that cannot be read proves nothing -------------------------------------
# What a damaged, restored or hand-edited board can hold where every build stores a SHA-256.
UNREADABLE: dict[str, Callable[[str], Any]] = {
    "blank": lambda real: "", "placeholder": lambda real: "h", "short": lambda real: real[:4],
    "nonhex": lambda real: "X" * 64, "uppercase": str.upper,
    "blob": lambda real: real.encode("ascii"),
}


def _damage(conn: sqlite3.Connection, conv: str, turn: int, damage: str) -> str:
    """Store an unreadable digest where the board recorded the turn's (returns the real one)."""
    (real,) = conn.execute("SELECT text_hash FROM events WHERE conv_id = ? AND turn_index = ?",
                           (conv, turn)).fetchone()
    with immediate(conn):
        conn.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = ?",
                     (UNREADABLE[damage](str(real)), conv, turn))
    return str(real)


@pytest.mark.parametrize("rewritten", [False, True])
@pytest.mark.parametrize("damage", sorted(UNREADABLE))
def test_an_unreadable_digest_withholds_the_chat_from_workers(
        env: Any, damage: str, rewritten: bool) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    run_id = plan_run(conn, paths, cfg, roots=[_plant(root)])["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    _withdraw(conn, f"{alpha}:0-0")
    _damage(conn, alpha, 1, damage)
    if rewritten:  # a restore also left other text under the same event, revision and place
        _rewrite(paths, alpha, 1, text=STALE)
    seen = _drain(conn, paths, cfg, run_id)
    assert "mariner" in seen and alpha.lower() not in seen
    assert "sunflower" not in seen and "nutshell" not in seen and "lanternfish" not in seen
    seg = _segment(conn, run_id, alpha)
    assert (seg["state"], seg["reason"]) == ("EXCLUDED_PRIVATE_DEFERRED", MISMATCH)
    assert _segment(conn, run_id, beta)["state"] == "MAPPED_SIGNAL"
    assert _claims(conn) == [MAR]


@pytest.mark.parametrize("damage", sorted(UNREADABLE))
def test_session_analysis_keeps_every_turn_but_the_unprovable_one(env: Any, damage: str) -> None:
    conn, paths, root = env
    run_id = plan_run(conn, paths, config_from_mapping(PULL),
                      roots=[_plant(root, SPREAD)])["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    _damage(conn, alpha, 1, damage)
    sessions = _sessions(conn, paths, run_id)
    assert [(e.turn_index, e.text) for e in sessions[alpha].events] == [(0, NUT), (2, KITE)]
    assert [(ep.turn_start, ep.turn_end) for ep in sessions[alpha].episodes] == [(0, 0), (2, 2)]
    assert [e.text for e in sessions[beta].events] == [MAR]
    proj = open_run_projection(paths)
    try:
        loaded = _load_session(conn, alpha, proj)
    finally:
        proj.close()
    assert loaded is not None
    assert [(e["turn_index"], e["text"]) for e in loaded[1]] == [(0, NUT), (2, KITE)]


def test_an_unreadable_digest_on_a_withdrawn_turn_leaves_no_echo_ruled_out(env: Any) -> None:
    conn, paths, root = env
    chat: list[Turn] = [("user", SUN), ("assistant", ECHO), ("user", NUT)]
    run_id = plan_run(conn, paths, config_from_mapping(PULL), roots=[_plant(root, chat)])["run_id"]
    alpha, beta = _conv(conn, "alpha"), _conv(conn, "beta")
    _withdraw(conn, f"{alpha}:0-0")
    assert [e.turn_index for e in _sessions(conn, paths, run_id)[alpha].events] == [2]
    _damage(conn, alpha, 0, "nonhex")  # the withdrawn text itself can no longer be proven
    sessions = _sessions(conn, paths, run_id)
    assert alpha not in sessions and beta in sessions
    assert SUN_GRAM not in repr(sessions).lower() and "mariner" in repr(sessions).lower()


@pytest.mark.parametrize("rewritten", [False, True])
def test_a_rescan_of_the_unchanged_source_records_the_real_digest_again(
        env: Any, rewritten: bool) -> None:
    conn, paths, root = env
    cfg = config_from_mapping(PULL)
    home = _plant(root)
    plan_run(conn, paths, cfg, roots=[home])
    alpha = _conv(conn, "alpha")
    real = _damage(conn, alpha, 1, "short")
    if rewritten:
        _rewrite(paths, alpha, 1, text=STALE)
    run_id = plan_run(conn, paths, cfg, roots=[home])["run_id"]  # nothing changed in the source
    assert conn.execute("SELECT text_hash FROM events WHERE conv_id = ? AND turn_index = 1",
                        (alpha,)).fetchone()[0] == real == text_digest(NUT)
    session = _sessions(conn, paths, run_id)[alpha]
    assert [(e.turn_index, e.text) for e in session.events] == [(0, SUN), (1, NUT)]
    seen = _drain(conn, paths, cfg, run_id)
    assert "sunflower" in seen and "nutshell" in seen and "mariner" in seen
    assert "lanternfish" not in seen


@pytest.mark.parametrize("nested", [False, True])
def test_a_rolled_back_digest_repair_proves_neither_the_live_turn_nor_the_pin(
        env: Any, nested: bool) -> None:
    conn, paths, root = env
    run_id = plan_run(conn, paths, config_from_mapping(PULL), roots=[_plant(root)])["run_id"]
    alpha = _conv(conn, "alpha")
    real = _damage(conn, alpha, 1, "nonhex")
    pin = history.pin_row(conn, run_id, alpha)
    assert pin is not None
    with contextlib.closing(open_projection(projection_path(paths))) as proj:

        def live() -> list[int]:
            found = {s.conv_id: s for s in load_board_sessions(conn, proj, run_id=run_id)}
            return [e.turn_index for e in found[alpha].events]

        def frozen() -> list[tuple[str, str]]:
            return [(str(t["text"]), str(t["text_hash"])) for t in history.pinned_turn_range(
                proj, str(pin["pin_hash"]), 1, 1, binding=(pin, alpha))]

        with pytest.raises(triage.UnprovenUnit):  # a refusal kept for this state of the stores
            triage.load_view(conn, proj, run_id, alpha, 0)
        assert live() == [0]
        conn.execute("BEGIN")  # a temporary repair of the live event
        if nested:
            conn.execute("SAVEPOINT repair")
        conn.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = 1",
                     (real, alpha))
        assert [t[0] for t in triage.load_view(conn, proj, run_id, alpha, 0).turns] == [0, 1]
        assert live() == [0, 1]
        conn.execute("ROLLBACK TO repair" if nested else "ROLLBACK")
        with pytest.raises(triage.UnprovenUnit):
            triage.load_view(conn, proj, run_id, alpha, 0)
        assert live() == [0]
        if nested:
            conn.rollback()
            with pytest.raises(triage.UnprovenUnit):
                triage.load_view(conn, proj, run_id, alpha, 0)
            assert live() == [0]
        # The run's frozen pin never read the live digest: it verifies by its own.
        assert frozen() == [(NUT, real)]
        # An unreadable pinned digest is refused, and so it stays after its repair rolls back.
        (raw,) = proj.execute("SELECT turn_json FROM projection_evidence_turns WHERE "
                              "pin_hash = ? AND turn_index = 1", (pin["pin_hash"],)).fetchone()
        damaged = history.canonical_json({**json.loads(raw), "text_hash": "X" * 64})
        sql = ("UPDATE projection_evidence_turns SET turn_json = ? WHERE pin_hash = ? "
               "AND turn_index = 1")
        with proj:
            proj.execute(sql, (damaged, pin["pin_hash"]))
        with pytest.raises(InvariantError):
            frozen()
        proj.execute("BEGIN")
        if nested:
            proj.execute("SAVEPOINT repair")
        proj.execute(sql, (raw, pin["pin_hash"]))
        assert frozen() == [(NUT, real)]
        proj.execute("ROLLBACK TO repair" if nested else "ROLLBACK")
        with pytest.raises(InvariantError):
            frozen()
        if nested:
            proj.rollback()
            with pytest.raises(InvariantError):
                frozen()
