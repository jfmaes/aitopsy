"""A conversation read again keeps every withdrawal on its evidence.

Synthetic sessions only, each in a disposable profile with an explicit ``--root``,
``--state-dir`` and ``--config``. A transcript read again may insert, remove or reorder
turns ahead of a withdrawn one. The withdrawal must follow the withdrawn turn to its new
position, keep holding the original position for the frozen evidence of earlier runs, and
fail closed (the whole conversation) when the withdrawn turn itself was edited, split or
deleted. Appends, repeated scans and a privacy setting that only re-renders text change
nothing. Exercised through the real CLI (plan-run and incremental re-ingest, worker
claims, ``show --run`` on the sealed older run, ``carry-withdrawals`` after the change,
explicit ranges and decision/artifact tombstones) and through the persistence helpers.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import shutil
import sqlite3
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.migrate import open_board
from aitopsy.cli import run as cli_run
from aitopsy.config import config_from_mapping
from aitopsy.domain.evidence import SpanRef
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import parse_data_block, plan_run
from aitopsy.pipeline import persist as ppers
from aitopsy.pipeline import withdrawal_refresh as wr

SUN = "Retain the sunflower export as plain text in src/sunflower.py for the weekly shop report."
NUT = "Use src/nutshell.py for assembling the annual vendor tax summaries before distribution."
MAR = "Keep the mariner documentation in src/mariner.py concise for the next release."
NEW = "Retain basic records in src/ledger.py after the invoice was dispatched to the client."
HOSTED = ("Retain the sunflower export on files.shop.internal as plain text in "
          "src/sunflower.py for the weekly shop report.")
FACTS = {"sunflower": SUN, "nutshell": NUT, "mariner": MAR}
PULL = '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'

Turn = tuple[str, str, str]  # (native message id, timestamp, text)
FIRST: Turn = ("a0", "2026-03-19T13:03:00Z", SUN)
SECOND: Turn = ("a1", "2026-03-19T13:03:01Z", NUT)
INTRO: Turn = ("intro", "2026-03-18T12:15:00Z", NEW)  # sorts ahead of every recorded turn
LATER: Turn = ("later", "2026-03-19T16:15:00Z", NEW)  # sorts after them: an append


def _sid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aitopsy-refresh-{name}"))


def _write(home: Path, name: str, turns: Sequence[Turn], cwd: Path) -> None:
    folder = home / ".claude" / "projects" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"uuid": mid, "sessionId": _sid(name), "cwd": str(cwd), "type": "user",
             "timestamp": stamp, "message": {"role": "user", "content": text}}
            for mid, stamp, text in turns]
    (folder / f"{_sid(name)}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _cli(root: Path, *args: str, code: int = 0) -> dict[str, Any]:
    out = io.StringIO()
    argv = ["--json", "--state-dir", str(root / "state"), "--config", str(root / "config.toml"),
            *args]
    with contextlib.redirect_stderr(io.StringIO()):
        got = cli_run(argv, out=out)
    reply = json.loads(out.getvalue())
    assert got == code, reply
    return reply["data"] if code == 0 else reply


def _query(root: Path, sql: str, *params: Any) -> list[tuple[Any, ...]]:
    path = root / "state" / "blackboard.sqlite"
    with contextlib.closing(sqlite3.connect(f"{path.as_uri()}?mode=ro", uri=True)) as db:
        return [tuple(r) for r in db.execute(sql, params)]


@dataclass(slots=True)
class Profile:
    root: Path
    home: Path
    cwd: Path
    alpha: str
    beta: str
    first: str  # the plan recorded before the transcript changed

    def write(self, *turns: Turn, cwd: Path | None = None) -> None:
        _write(self.home, "alpha", turns, cwd or self.cwd)

    def plan(self) -> dict[str, Any]:
        return _cli(self.root, "plan-run", "--root", str(self.home))

    def blocks(self, conv: str | None = None) -> set[tuple[int, int, str, str]]:
        return {(int(a), int(b), str(c), str(r)) for a, b, c, r in _query(
            self.root, "SELECT turn_start, turn_end, cohort, reason FROM evidence_suppressions "
                       "WHERE conv_id = ?", conv or self.alpha)}

    def seen(self, run_id: str | None = None) -> str:
        """Every pack a worker can claim now, lowercased (claims only: nothing is answered)."""
        leases = []
        for _ in range(8):
            args = ("--run", run_id) if run_id else ()
            lease = _cli(self.root, "work", "claim", "--worker", "w", *args)["lease"]
            if not lease:
                break
            leases.append(json.dumps(lease))
        return "".join(leases).lower()


def _profile(tmp_path: Path, *, ranges: Sequence[str] = ("0-0",), reason: str = "PROJECT_STOPPED",
             turns: Sequence[Turn] = (FIRST, SECOND), config: str = PULL) -> Profile:
    root = tmp_path / "origin"
    root.mkdir(parents=True)
    (root / "config.toml").write_text(config, encoding="utf-8")
    home, cwd = root / "home", root / "fixture-repo"
    cwd.mkdir()
    _write(home, "alpha", turns, cwd)
    _write(home, "beta", [("b0", "2026-03-19T13:04:00Z", MAR)], cwd)
    first = _cli(root, "plan-run", "--root", str(home))["plan_id"]
    ids = dict(_query(root, "SELECT native_id, conv_id FROM conversations"))
    profile = Profile(root, home, cwd, ids[_sid("alpha")], ids[_sid("beta")], first)
    for rng in ranges:
        _cli(root, "suppress", "--evidence", f"{profile.alpha}:{rng}", "--reason", reason)
    return profile


def _issues(plan: dict[str, Any], code: str) -> list[dict[str, Any]]:
    return [i for i in plan["ingest"]["issues"] if i.get("code") == code]


# -- plan-run re-ingest: an inserted turn ahead of the withdrawn one ----------------------
def test_inserted_turn_moves_the_withdrawal_with_its_text(tmp_path: Path) -> None:
    p = _profile(tmp_path)
    p.write(INTRO, FIRST, SECOND)
    plan = p.plan()
    assert p.blocks() == {(0, 0, "", "PROJECT_STOPPED"),  # kept: older runs' frozen turn 0
                          (1, 1, wr.COHORT, "PROJECT_STOPPED")}  # the withdrawn text, moved
    assert _issues(plan, "withdrawal_moved") == [
        {"code": "withdrawal_moved", "conv_id": p.alpha, "blocks": 1,
         "message": "withdrawn turns moved in this refresh; the withdrawal now also covers "
                    "their new positions"}]
    assert "sunflower" not in json.dumps(plan).lower()  # counts and ids only
    assert p.blocks(p.beta) == set()  # an unrelated chat is untouched
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "nutshell" in seen and "mariner" in seen
    # The same transcript again (a repeated scan) changes nothing.
    again = p.plan()
    assert again["ingest"]["issues"] == [] and p.blocks() == {
        (0, 0, "", "PROJECT_STOPPED"), (1, 1, wr.COHORT, "PROJECT_STOPPED")}
    assert "sunflower" not in p.seen(again["plan_id"])


def test_sealed_older_run_keeps_its_hold_and_offers_nothing(tmp_path: Path) -> None:
    p = _profile(tmp_path)
    project = _query(p.root, "SELECT project_key FROM conversations WHERE conv_id = ?",
                     p.alpha)[0][0]
    p.write(INTRO, FIRST, SECOND)
    p.plan()
    frozen = SpanRef.from_text(p.alpha, 0, 0, SUN, 0, len(SUN)).format()
    refused = _cli(p.root, "show", frozen, "--run", p.first, "--project", project, code=6)
    assert refused["error"]["details"]["rule"] == "evidence.withdrawn"
    live = SpanRef.from_text(p.alpha, 1, 1, SUN, 0, len(SUN)).format()
    assert _cli(p.root, "show", live, code=6)["error"]["details"]["rule"] == "evidence.withdrawn"
    moved = SpanRef.from_text(p.alpha, 2, 2, NUT, 0, len(NUT)).format()
    assert _cli(p.root, "show", moved)["text"] == NUT  # the neighbour reopens at its new turn
    assert "sunflower" not in p.seen(p.first)  # the older plan's units drifted: deferred


# -- the transfer after the shift (change before carry) -----------------------------------
@pytest.mark.parametrize("text", ["changed", "prior"])
def test_carry_after_the_change_keeps_the_withdrawal(tmp_path: Path, text: str) -> None:
    p = _profile(tmp_path)
    inbox = tmp_path / "target" / "inbox-copy"
    if text == "prior":
        shutil.copytree(p.home, inbox)
    p.write(INTRO, FIRST, SECOND)
    p.plan()
    if text == "changed":
        shutil.copytree(p.home, inbox)
    target = tmp_path / "target"
    (target / "config.toml").write_text(PULL, encoding="utf-8")
    run_id = _cli(target, "plan-run", "--root", str(inbox))["plan_id"]
    args = ("carry-withdrawals", "--from-state", str(p.root / "state"))
    report = _cli(target, *args, "--commit")
    assert report["target"]["added"] == report["target"]["planned"] > 0
    assert _cli(target, *args)["target"]["additions"] == 0
    seen = Profile(target, inbox, p.cwd, p.alpha, p.beta, run_id).seen(run_id)
    assert "sunflower" not in seen and "mariner" in seen
    if text == "changed":  # the same text: exact blocks, the neighbour stays available
        assert "nutshell" in seen and report["matched"]["ranges_withheld"] == 0


# -- healthy controls: appends, repeated scans and a re-rendering setting ------------------
def test_append_and_repeated_scans_change_nothing(tmp_path: Path) -> None:
    p = _profile(tmp_path)
    before = p.blocks()
    p.write(FIRST, SECOND, LATER)
    plan = p.plan()
    assert plan["ingest"]["issues"] == [] and p.blocks() == before
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "nutshell" in seen and "basic records" in seen
    assert p.plan()["ingest"]["issues"] == [] and p.blocks() == before


def test_single_withdrawn_turn_keeps_an_appended_turn_available(tmp_path: Path) -> None:
    p = _profile(tmp_path, turns=(FIRST,))
    p.write(FIRST, LATER)
    plan = p.plan()
    assert p.blocks() == {(0, 0, "", "PROJECT_STOPPED")}
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "basic records" in seen


def test_a_setting_that_only_rerenders_text_is_no_change(tmp_path: Path) -> None:
    p = _profile(tmp_path, turns=(("a0", FIRST[1], HOSTED), SECOND))
    hashes = _query(p.root, "SELECT text_hash FROM events WHERE conv_id = ? AND turn_index = 0",
                    p.alpha)
    (p.root / "config.toml").write_text(PULL + "[privacy]\nparameterize_hosts = false\n",
                                        encoding="utf-8")
    plan = p.plan()
    assert _query(p.root, "SELECT text_hash FROM events WHERE conv_id = ? AND turn_index = 0",
                  p.alpha) != hashes  # the withdrawn turn was re-rendered
    assert plan["ingest"]["issues"] == [] and p.blocks() == {(0, 0, "", "PROJECT_STOPPED")}
    assert "nutshell" in p.seen(plan["plan_id"])
    # Re-rendered *and* moved: anchored by its source digest, not withheld whole.
    (p.root / "config.toml").write_text(PULL, encoding="utf-8")
    p.write(INTRO, ("a0", FIRST[1], HOSTED), SECOND)
    plan = p.plan()
    assert p.blocks() == {(0, 0, "", "PROJECT_STOPPED"), (1, 1, wr.COHORT, "PROJECT_STOPPED")}
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "nutshell" in seen


# -- no safe match: fail closed --------------------------------------------------------------
@pytest.mark.parametrize("change", ["edited", "deleted", "split", "edited-and-moved"])
def test_a_changed_withdrawn_turn_withholds_the_conversation(tmp_path: Path,
                                                             change: str) -> None:
    p = _profile(tmp_path)
    edited = ("a0", FIRST[1], SUN.replace("weekly", "monthly"))
    turns = {
        "edited": (edited, SECOND),
        "deleted": (SECOND,),
        "split": (("a0", FIRST[1], SUN[:40]), ("a0b", "2026-03-19T13:03:00.500000Z", SUN[40:]),
                  SECOND),
        "edited-and-moved": (INTRO, edited, SECOND),
    }[change]
    p.write(*turns)
    plan = p.plan()
    assert (-1, -1, wr.CONSERVATIVE_COHORT, "PROJECT_STOPPED") in p.blocks()
    assert (0, 0, "", "PROJECT_STOPPED") in p.blocks()  # nothing is dropped
    assert [i["conv_id"] for i in _issues(plan, "withdrawal_held_whole")] == [p.alpha]
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "monthly" not in seen and "nutshell" not in seen
    assert "mariner" in seen  # other chats stay available
    seg = _query(p.root, "SELECT state, reason FROM segment_ledger WHERE run_id = ? "
                         "AND conv_id = ?", plan["plan_id"], p.alpha)
    assert seg == [("EXCLUDED_USER", "withdrawn:PROJECT_STOPPED")]
    assert p.plan()["ingest"]["issues"] == []  # recorded once


@pytest.mark.parametrize("change", ["removed-ahead", "reordered"])
def test_turns_moving_up_never_expose_the_withdrawn_turn(tmp_path: Path, change: str) -> None:
    p = _profile(tmp_path, turns=(INTRO, FIRST, SECOND), ranges=("1-1",),
                 reason="BIO_CORRECTION")
    earliest = ("a1", "2026-03-17T10:00:00Z", NUT)  # turns are ordered by their timestamps
    p.write(*{"removed-ahead": (FIRST, SECOND), "reordered": (earliest, INTRO, FIRST)}[change])
    plan = p.plan()
    # The live projection cannot yet re-key turns that move to a lower index (its event ids
    # are unique): such a re-read keeps the recorded evidence and its withdrawals as they
    # were (``recorded_evidence_kept``). Should it be refreshed, the block follows the text.
    kept = _issues(plan, "recorded_evidence_kept")
    moved = {"removed-ahead": (0, 0), "reordered": (2, 2)}[change]
    assert (1, 1, "", "BIO_CORRECTION") in p.blocks()
    assert [i["conv_id"] for i in kept] == [p.alpha] or (
        (*moved, wr.COHORT, "BIO_CORRECTION") in p.blocks())
    assert "sunflower" not in p.seen(plan["plan_id"])


@pytest.mark.parametrize(("order", "block", "moved"), [
    ((1, 2), (1, 1), (0, 0)),  # the turn ahead was removed
    ((2, 0, 1), (1, 1), (2, 2)),  # reordered
    ((0, 2), (1, 1), None),  # the withdrawn turn itself was removed: fail closed
])
def test_refresh_guard_follows_turns_that_move_up(tmp_path: Path, order: tuple[int, ...],
                                                  block: tuple[int, int],
                                                  moved: tuple[int, int] | None) -> None:
    conn, paths, home = _board(tmp_path)
    cwd = tmp_path / "fixture-repo"
    cwd.mkdir()
    cfg = config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": "local_only"}})
    try:
        _write(home, "alpha", (INTRO, FIRST, SECOND), cwd)
        plan_run(conn, paths, cfg, roots=[home])
        alpha = str(conn.execute("SELECT conv_id FROM conversations").fetchone()[0])
        with immediate(conn):
            conn.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                         "cohort, reason, suppressed_at) VALUES (?, ?, ?, '', "
                         "'OPERATOR_RETRACT', ?)", (alpha, *block, utc_now_iso()))
        cols = ("event_id, conv_id, turn_index, author_kind, message_kind, trust_tier, ts, "
                "text_hash, object_hash, char_len, meta_json")
        rows = conn.execute(f"SELECT {cols} FROM events WHERE conv_id = ? ORDER BY turn_index",
                            (alpha,)).fetchall()
        with immediate(conn):  # a refresh as persist_batch performs it, minus the projection
            guard = wr.RefreshGuard(conn, [alpha])
            held = guard.capture(alpha)
            conn.execute("DELETE FROM occurrences WHERE conv_id = ?", (alpha,))
            conn.execute("DELETE FROM events WHERE conv_id = ?", (alpha,))
            for index, old in enumerate(order):
                row = list(rows[old])
                row[2] = index
                conn.execute(f"INSERT INTO events ({cols}) VALUES ({','.join('?' * 11)})", row)
            outcome = guard.apply(held)
        found = {(int(a), int(b), str(c)) for a, b, c in conn.execute(
            "SELECT turn_start, turn_end, cohort FROM evidence_suppressions")}
        if moved is None:
            assert outcome == wr.Outcome(alpha, whole=True)
            assert found == {(*block, ""), (-1, -1, wr.CONSERVATIVE_COHORT)}
        else:
            assert outcome == wr.Outcome(alpha, (moved,))
            assert found == {(*block, ""), (*moved, wr.COHORT)}
    finally:
        conn.close()


def test_repeated_withdrawn_text_is_anchored_by_context_or_held_everywhere(
        tmp_path: Path) -> None:
    p = _profile(tmp_path)
    copy = ("again", "2026-03-19T15:00:00Z", SUN)
    p.write(INTRO, FIRST, SECOND, copy)
    plan = p.plan()  # the unique exact context (SUN then NUT) selects turn 1
    assert p.blocks() == {(0, 0, "", "PROJECT_STOPPED"), (1, 1, wr.COHORT, "PROJECT_STOPPED")}
    assert "sunflower" not in p.seen(plan["plan_id"])  # the copy at 3 is a withheld echo
    q = _profile(tmp_path / "single", turns=(FIRST,))
    q.write(INTRO, FIRST, copy)
    q.plan()  # no context can choose: every exact occurrence is held
    assert q.blocks() == {(0, 0, "", "PROJECT_STOPPED"), (1, 1, wr.COHORT, "PROJECT_STOPPED"),
                          (2, 2, wr.COHORT, "PROJECT_STOPPED")}


def test_a_range_whose_turns_moved_apart_is_held_turn_by_turn(tmp_path: Path) -> None:
    third = ("a2", "2026-03-19T13:03:02Z", MAR.replace("mariner", "lantern"))
    p = _profile(tmp_path, turns=(FIRST, SECOND, third), ranges=("0-1",),
                 reason="TIER0_COMPLIANCE")
    between = ("mid", "2026-03-19T13:03:00.500000Z", NEW)
    p.write(INTRO, FIRST, between, SECOND, third)
    plan = p.plan()
    assert p.blocks() == {(0, 1, "", "TIER0_COMPLIANCE"), (3, 3, wr.COHORT, "TIER0_COMPLIANCE")}
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "nutshell" not in seen and "lantern" in seen


# -- derived identities: a session re-observed under another project shifts -------------
def test_a_derived_identity_keeps_its_withdrawal_through_a_shift(tmp_path: Path) -> None:
    p = _profile(tmp_path, ranges=())
    elsewhere = p.root / "other-repo"
    elsewhere.mkdir()
    p.write(FIRST, SECOND, cwd=elsewhere)
    p.plan()
    derived = next(c for (c,) in _query(p.root, "SELECT conv_id FROM conversations")
                   if c.startswith(f"{p.alpha}~"))
    _cli(p.root, "suppress", "--evidence", f"{derived}:0-0", "--reason", "NOISE_COHORT")
    p.write(INTRO, FIRST, SECOND, cwd=elsewhere)
    plan = p.plan()
    assert (1, 1, wr.COHORT, "NOISE_COHORT") in p.blocks(derived)
    assert p.blocks() == {(0, 0, "", "NOISE_COHORT")}  # the recorded identity did not change
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "nutshell" in seen


# -- decision and artifact tombstones (real CLI: map, fold, compile, suppress) ------------
def _answer(lease: dict[str, Any]) -> dict[str, Any]:
    out = []
    for unit in parse_data_block(lease["messages"][-1]["content"])["units"]:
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
                          "intent": "Review the reports", "outcome": "unknown"}]}
        if cands:
            disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=cands)
        else:
            disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                        gist_terms=unit["tail_challenge"]["gist_hints"][:3])
        out.append(disp)
    return {"schema": "map.v1", "dispositions": out}


def _drain(root: Path, seen: list[str] | None = None) -> None:
    answer = root / "answer.json"
    for _ in range(12):
        lease = _cli(root, "work", "claim", "--worker", "w")["lease"]
        if not lease:
            return
        if seen is not None:
            seen.append(json.dumps(lease).lower())
        answer.write_text(json.dumps(_answer(lease)), encoding="utf-8")
        assert _cli(root, "work", "submit", lease["lease_id"], str(answer))["accepted"]
    raise AssertionError("queue never drained")


@pytest.mark.parametrize("target", ["decision", "artifact"])
def test_a_withdrawn_decision_or_artifact_follows_its_moved_turn(tmp_path: Path,
                                                                 target: str) -> None:
    p = _profile(tmp_path, ranges=())
    _drain(p.root)
    assert _cli(p.root, "run", "--plan", p.first)["status"] == "COMPLETED"
    if target == "decision":
        tid = next(d for d, s in _query(p.root, "SELECT decision_id, statement FROM "
                                                "decision_records") if "sunflower" in s)
    else:
        tid = next(a for a, r in _query(p.root, "SELECT artifact_id, span_ref FROM "
                                                "artifact_evidence WHERE verified = 1")
                   if r.startswith(f"{p.alpha}:0-0#"))
    applied = _cli(p.root, "suppress", "--ids", tid, "--reason", "BIO_CORRECTION")["applied"]
    assert applied.get("decisions_suppressed") == 1 and applied.get("artifacts_suppressed", 0) >= 1
    assert p.blocks() == set()  # a tombstone, not an evidence block, until the turn moves
    p.write(INTRO, FIRST, SECOND)
    plan = p.plan()
    assert p.blocks() == {(1, 1, wr.COHORT, "BIO_CORRECTION")}
    seen = p.seen(plan["plan_id"])
    assert "sunflower" not in seen and "nutshell" in seen
    assert p.plan()["ingest"]["issues"] == [] and len(p.blocks()) == 1


# -- incremental re-ingest after a completed run -----------------------------------------
def test_incremental_reingest_after_an_insert_never_offers_the_withdrawn_turn(
        tmp_path: Path) -> None:
    p = _profile(tmp_path, ranges=())
    _drain(p.root)
    assert _cli(p.root, "run", "--plan", p.first)["status"] == "COMPLETED"
    _cli(p.root, "suppress", "--evidence", f"{p.alpha}:0-0", "--reason", "TIER0_COMPLIANCE")
    p.write(INTRO, FIRST, SECOND)
    seen: list[str] = []
    runs: list[str] = []
    for _ in range(4):
        out = _cli(p.root, "run", "--incremental")
        runs += [out["run_id"]] if out.get("run_id") else []
        if out["status"] != "AWAITING_WORKERS":
            break
        _drain(p.root, seen)
    assert out["status"] in ("COMPLETED", "NO_CHANGES"), out
    assert (1, 1, wr.COHORT, "TIER0_COMPLIANCE") in p.blocks()
    assert seen and "sunflower" not in "".join(seen) and "nutshell" in "".join(seen)
    report = _cli(p.root, "verify", "--run", runs[-1], "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0
    assert _cli(p.root, "replay", "--verify")["ok"]


# -- persistence helpers: same transaction, rollback, memory maps -----------------------
def _board(tmp_path: Path) -> tuple[sqlite3.Connection, Any, Path]:
    paths = resolve_paths(state_dir=tmp_path / "state", config=tmp_path / "cfg.toml", env={})
    return open_board(paths.board_path), paths, tmp_path / "home"


def test_a_failed_refresh_rolls_back_its_blocks_with_the_events(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    conn, paths, home = _board(tmp_path)
    cwd = tmp_path / "fixture-repo"
    cwd.mkdir()
    cfg = config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": "local_only"}})
    try:
        _write(home, "alpha", (FIRST, SECOND), cwd)
        plan_run(conn, paths, cfg, roots=[home])
        alpha = str(conn.execute("SELECT conv_id FROM conversations").fetchone()[0])
        with immediate(conn):
            conn.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                         "cohort, reason, suppressed_at) VALUES (?, 0, 0, '', "
                         "'OPERATOR_RETRACT', ?)", (alpha, utc_now_iso()))
        events = conn.execute("SELECT turn_index, text_hash FROM events WHERE conv_id = ? "
                              "ORDER BY turn_index", (alpha,)).fetchall()
        _write(home, "alpha", (INTRO, FIRST, SECOND), cwd)

        def fail(*_args: Any, **_kwargs: Any) -> int:
            raise sqlite3.OperationalError("simulated failure after the blocks were added")

        monkeypatch.setattr(ppers, "inherit_suppressions", fail)
        with pytest.raises(sqlite3.OperationalError):
            plan_run(conn, paths, cfg, roots=[home])

        def starts() -> list[int]:
            return sorted(int(r[0]) for r in conn.execute(
                "SELECT turn_start FROM evidence_suppressions"))

        assert starts() == [0]
        assert [tuple(r) for r in conn.execute(
            "SELECT turn_index, text_hash FROM events WHERE conv_id = ? ORDER BY turn_index",
            (alpha,))] == [tuple(r) for r in events]
        monkeypatch.undo()
        plan_run(conn, paths, cfg, roots=[home])
        assert starts() == [0, 1]
    finally:
        conn.close()


def _tombstone(conn: sqlite3.Connection, aid: str, kind: str, ref: str, project: str) -> None:
    body = hashlib.sha256(aid.encode()).hexdigest()
    now = utc_now_iso()
    with immediate(conn):
        conn.execute("INSERT INTO objects (hash, kind, size_bytes, body, created_at) "
                     "VALUES (?, 'text', 0, x'', ?)", (body, now))
        conn.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, privacy_lane, "
                     "status, created_at, updated_at) VALUES (?, ?, 't', ?, 'local_only', "
                     "'RETRACTED', ?, ?)", (aid, kind, body, now, now))
        conn.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, verified) "
                     "VALUES (?, ?, 1)", (aid, ref))
        conn.execute("INSERT INTO artifact_suppressions (project_key, target_kind, target_id, "
                     "reason, prior_status, artifact_version, body_hash, evidence_hash, "
                     "suppressed_at) VALUES (?, 'artifact', ?, 'NOISE_COHORT', 'VERIFIED', 1, "
                     "?, ?, ?)", (project, aid, body, body, now))


def test_memory_map_citations_stay_excluded_like_the_suppression_index(tmp_path: Path) -> None:
    conn, paths, home = _board(tmp_path)
    cwd = tmp_path / "fixture-repo"
    cwd.mkdir()
    cfg = config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": "local_only"}})
    try:
        _write(home, "alpha", (FIRST, SECOND), cwd)
        _write(home, "beta", (("b0", "2026-03-19T13:04:00Z", MAR), SECOND), cwd)
        plan_run(conn, paths, cfg, roots=[home])
        ids = dict(conn.execute("SELECT native_id, conv_id FROM conversations").fetchall())
        alpha, beta = ids[_sid("alpha")], ids[_sid("beta")]
        project = str(conn.execute("SELECT project_key FROM conversations WHERE conv_id = ?",
                                   (alpha,)).fetchone()[0])
        rollup = SpanRef.from_text(alpha, 0, 0, SUN, 0, len(SUN)).format()
        _tombstone(conn, "ar_mm_rollup", "memory_map", rollup, project)
        doc = SpanRef.from_text(beta, 0, 0, MAR, 0, len(MAR)).format()
        _tombstone(conn, "ar_kd_note", "knowledge_doc", doc, project)
        _write(home, "alpha", (INTRO, FIRST, SECOND), cwd)
        _write(home, "beta", (INTRO, ("b0", "2026-03-19T13:04:00Z", MAR), SECOND), cwd)
        plan_run(conn, paths, cfg, roots=[home])
        rows = conn.execute("SELECT conv_id, turn_start, turn_end, cohort, reason "
                            "FROM evidence_suppressions ORDER BY conv_id").fetchall()
        assert [tuple(r) for r in rows] == [(beta, 1, 1, wr.COHORT, "NOISE_COHORT")]
    finally:
        conn.close()


def test_a_block_recorded_on_a_derived_identity_alone_is_relocated(tmp_path: Path) -> None:
    conn, paths, home = _board(tmp_path)
    first, second = tmp_path / "repo-a", tmp_path / "repo-b"
    first.mkdir()
    second.mkdir()
    cfg = config_from_mapping({"inference": {"mode": "work_pull", "worker_lane": "local_only"}})
    try:
        _write(home, "alpha", (FIRST, SECOND), first)
        plan_run(conn, paths, cfg, roots=[home])
        _write(home, "alpha", (FIRST, SECOND), second)
        plan_run(conn, paths, cfg, roots=[home])
        derived = next(str(c) for (c,) in conn.execute("SELECT conv_id FROM conversations")
                       if "~" in str(c))
        with immediate(conn):  # only the derived identity: nothing to inherit from its base
            conn.execute("INSERT INTO evidence_suppressions (conv_id, turn_start, turn_end, "
                         "cohort, reason, suppressed_at) VALUES (?, 0, 0, 'x', "
                         "'BIO_CORRECTION', ?)", (derived, utc_now_iso()))
        _write(home, "alpha", (INTRO, FIRST, SECOND), second)
        plan_run(conn, paths, cfg, roots=[home])
        rows = conn.execute("SELECT conv_id, turn_start, turn_end, cohort FROM "
                            "evidence_suppressions ORDER BY turn_start").fetchall()
        assert [tuple(r) for r in rows] == [(derived, 0, 0, "x"), (derived, 1, 1, wr.COHORT)]
    finally:
        conn.close()


# -- the anchoring rule itself ---------------------------------------------------------------
def _pairs(old: Sequence[str | None], new: Sequence[str | None],
           old_raw: Sequence[str | None] = (), new_raw: Sequence[str | None] = ()) -> Any:
    def mapping(seq: Sequence[str | None]) -> dict[int, str]:
        return {i: d for i, d in enumerate(seq) if d is not None}

    def sequence(seq: Sequence[str | None]) -> Any:
        positions: dict[str, list[int]] = {}
        for i, d in enumerate(seq):
            if d is not None:
                positions.setdefault(d, []).append(i)
        return list(seq), positions

    return ((mapping(old), sequence(new)), (mapping(old_raw), sequence(new_raw)))


@pytest.mark.parametrize(("old", "new", "span", "expected"), [
    ("SN", "SNX", (0, 0), [(0, 0)]),  # append: same position
    ("SN", "XSN", (0, 0), [(1, 1)]),  # insert ahead
    ("XSN", "SN", (1, 1), [(0, 0)]),  # removal ahead
    ("SN", "XSNS", (0, 0), [(1, 1)]),  # a later copy: the unique context decides
    ("S", "XSS", (0, 0), [(1, 1), (2, 2)]),  # no context decides: every exact occurrence
    ("SNM", "XSYNM", (0, 1), [(1, 1), (3, 3)]),  # the range came apart: turn by turn
    ("SN", "TN", (0, 0), None),  # edited
    ("SN", "N", (0, 0), None),  # deleted
    ("SNM", "SYM", (0, 1), None),  # one turn of the range edited
])
def test_locate(old: str, new: str, span: tuple[int, int],
                expected: list[tuple[int, int]] | None) -> None:
    assert wr.locate(_pairs(list(old), list(new)), *span) == expected


def test_locate_falls_back_to_the_source_digest_and_never_guesses() -> None:
    # The rendered text changed (a privacy setting), the source text did not.
    assert wr.locate(_pairs(list("SN"), list("TXN"), list("ab"), list("xab")), 0, 0) == [(1, 1)]
    # No digest for a recorded turn: nothing can prove where it went.
    assert wr.locate(_pairs([None, "N"], ["X", "S", "N"]), 0, 0) is None
