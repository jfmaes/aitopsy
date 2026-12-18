"""``replay --refold`` reconstructs who typed each cited turn (synthetic boards only).

The production Fold reads authorship from the evidence each citing run froze
(:class:`~aitopsy.pipeline.fold_checks.AuthorityReader`): a typed instruction is never
replaced by an unconfirmed assistant suggestion. The refold must reach the same decisions
from the same evidence -- for this run's candidates and for the earlier candidates behind
its prefix, in both directions, across runs and within one, after a later import rewrote
the roles (from the run's verified pin, never from the rewritten transcript), on boards
that froze no revision, hold no transcript or predate pins -- while keeping a genuine
difference (a model proposal, evidence lost since the run) visible. The live board and
projection are only read; the scratch board holds roles of cited turns, never text.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from test_wave8_thinking_compaction_watchdog import _seed_board

from aitopsy.board import ledger
from aitopsy.board.connection import connect
from aitopsy.board.migrate import open_board
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence import projection_history as ph
from aitopsy.evidence.projection import open_projection
from aitopsy.pipeline import replay_fold
from aitopsy.pipeline.fold import fold_run
from aitopsy.pipeline.fold_checks import AuthorityReader
from aitopsy.pipeline.replay_fold import refold_board, refold_run

PROJECT = "proj-refold-12345678"
TIMEOUT = ("Set database connection pool timeout inside src/cache.py to {} seconds before "
           "retrying failed requests during automated staging deployments under load.")
OTHER = "Rotate event journals in src/buffer.py after every successful nightly export run."
TYPED, ASSISTANT = "human_typed", "assistant"
HOLD = [("NOOP", "unconfirmed_contradiction")]
UPDATE = [("SUPERSEDE", None)]


class Profile:
    """A disposable board + projection pair written like a real profile."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.db = open_board(root / "blackboard.sqlite")
        self.proj = open_projection(root / "projection.sqlite")
        self.convs = _seed_board(self.db, self.proj, "2026-03-01", 12, state="MAPPED_SIGNAL",
                                 project_key=PROJECT)
        self.n = 0

    def close(self) -> None:
        self.proj.close()
        self.db.close()

    def author(self, conv: str, kind: str) -> None:
        """Who typed ``conv`` (its board events and its projected turns agree)."""
        self.db.execute("UPDATE events SET author_kind = ? WHERE conv_id = ?", (kind, conv))
        self.db.commit()
        self.proj.execute("UPDATE projection_turns SET author_kind = ? WHERE conv_id = ?",
                          (kind, conv))
        self.proj.commit()

    def add(self, conv: str, claim: str, *, run: str = "r1", day: int = 1,
            turn: int = 0) -> str:
        self.n += 1
        cid = f"k{self.n:05d}"
        ref = SpanRef.from_text(conv, turn, turn, claim, 0, len(claim)).format()
        self.db.execute(
            "INSERT INTO candidates (candidate_id, run_id, conv_id, segment_idx, kind, claim, "
            "quote, span_ref, anchors_json, project_key, ts, created_at, recommended_lane, "
            "bucket) VALUES (?,?,?,0,'knowledge_doc',?,?,?,?,?,?,'now','local_only',"
            "'general_dev')",
            (cid, run, conv, claim, claim, ref,
             json.dumps(["src/buffer.py" if "buffer" in claim else "src/cache.py"]), PROJECT,
             f"2026-03-{day:02d}T12:00:{self.n % 60:02d}Z"))
        self.db.commit()
        return cid

    def new_run(self, run: str, *convs: str) -> None:
        """``run`` freezes ``convs`` in its own ledger rows, as a later plan does."""
        ledger.create_run(self.db, run)
        for table in ("chat_ledger", "segment_ledger"):
            cols = [str(r[1]) for r in self.db.execute(f"PRAGMA table_info({table})")
                    if r[1] != "run_id"]
            for conv in convs:
                self.db.execute(
                    f"INSERT INTO {table} (run_id, {', '.join(cols)}) SELECT ?, "
                    f"{', '.join(cols)} FROM {table} WHERE run_id = 'r1' AND conv_id = ?",
                    (run, conv))
        self.db.commit()

    def fold(self, run: str, propose: Callable[..., Any] | None = None) -> list[tuple]:
        """Fold ``run`` as a completed run does: projection given, then evidence pinned."""
        fold_run(self.db, run, propose=propose, proj=self.proj)
        ph.pin_run_evidence(self.db, self.proj, run)
        self.db.execute("UPDATE runs SET status = 'COMPLETED' WHERE run_id = ?", (run,))
        self.db.commit()
        return [(str(k), json.loads(p or "{}").get("reason")) for k, p in self.db.execute(
            "SELECT op_kind, payload_json FROM project_folds WHERE run_id = ? ORDER BY seq",
            (run,))]

    def reimport(self, conv: str, kind: str, snap: str = "sn2") -> None:
        """A later import of ``conv``: a new snapshot whose roles say ``kind`` typed it."""
        self.db.execute(
            "INSERT OR IGNORE INTO snapshots VALUES (?, 'st1', 'file_copy', 'snap2', 'dg2', 10, "
            "1, '{}', '2026-03-20')", (snap,))
        self.db.execute("UPDATE conversations SET snapshot_id = ? WHERE conv_id = ?",
                        (snap, conv))
        self.db.execute("UPDATE events SET author_kind = ? WHERE conv_id = ?", (kind, conv))
        self.db.commit()
        self.proj.execute("UPDATE projection_turns SET author_kind = ?, source_revision = ? "
                          "WHERE conv_id = ?", (kind, snap, conv))
        self.proj.commit()

    def refold(self, run: str, *, projection: bool = True) -> dict[str, Any]:
        """``refold_run`` over read-only connections, exactly as the CLI opens them."""
        with contextlib.ExitStack() as stack:
            ro = stack.enter_context(contextlib.closing(
                connect(self.root / "blackboard.sqlite", readonly=True)))
            proj = stack.enter_context(contextlib.closing(
                connect(self.root / "projection.sqlite", readonly=True))) if projection else None
            return refold_run(ro, run_id=run, proj=proj)


@pytest.fixture()
def profile(tmp_path: Path) -> Iterator[Profile]:
    made = Profile(tmp_path)
    try:
        yield made
    finally:
        made.close()


def _same(out: dict[str, Any]) -> bool:
    """The refold reached exactly the recorded decisions and supersessions."""
    edges = out["supersede_edges"]
    return (out["decisions"]["delta"] == 0 and edges["added"] == [] == edges["removed"]
            and out["decisions"]["recorded"] == out["decisions"]["refolded"]
            and edges["recorded"] == edges["refolded"] and out["llm_calls"] == 0)


def _two_runs(profile: Profile, first: str, second: str) -> list[tuple]:
    """30 seconds by ``first`` (run r1), then 60 seconds by ``second`` (run r2)."""
    old, new = profile.convs[0], profile.convs[1]
    profile.author(old, first)
    profile.author(new, second)
    profile.add(old, TIMEOUT.format(30), day=1)
    profile.fold("r1")
    profile.new_run("r2", new)
    profile.add(new, TIMEOUT.format(60), run="r2", day=9)
    return profile.fold("r2")


# -- who typed it, across runs and within one ------------------------------------------------
@pytest.mark.parametrize(("first", "second", "recorded"), [
    (TYPED, ASSISTANT, HOLD),  # an unconfirmed suggestion never replaces a typed value
    (ASSISTANT, TYPED, UPDATE),  # a typed correction replaces a suggestion
    (TYPED, TYPED, UPDATE),  # authority ties: an ordinary update
    (ASSISTANT, ASSISTANT, UPDATE),
])
def test_refold_reconstructs_the_authority_of_both_runs(
        profile: Profile, first: str, second: str, recorded: list[tuple]) -> None:
    assert _two_runs(profile, first, second) == recorded
    assert _same(profile.refold("r2"))
    assert _same(profile.refold("r2", projection=False))  # no source changed: no pin needed


@pytest.mark.parametrize(("first", "second", "recorded"), [
    (TYPED, ASSISTANT, [("ADD_DECISION", None), *HOLD]),
    (ASSISTANT, TYPED, [("ADD_DECISION", None), *UPDATE]),
])
def test_same_run_authority_is_reconstructed(
        profile: Profile, first: str, second: str, recorded: list[tuple]) -> None:
    old, new = profile.convs[0], profile.convs[1]
    profile.author(old, first)
    profile.author(new, second)
    profile.add(old, TIMEOUT.format(30), day=1)
    profile.add(new, TIMEOUT.format(60), day=9)
    assert profile.fold("r1") == recorded
    out = profile.refold("r1")
    assert _same(out) and out["basis"] == "prefix_before_first_run_op"


def test_earlier_contributing_notes_keep_their_authority(profile: Profile) -> None:
    """A typed repeat that joined a suggestion makes it a typed decision for later runs."""
    first, repeat, update = profile.convs[0], profile.convs[1], profile.convs[2]
    profile.author(first, ASSISTANT)
    profile.author(update, ASSISTANT)
    profile.add(first, TIMEOUT.format(30), day=1)
    profile.fold("r1")
    profile.new_run("r2", repeat)
    profile.add(repeat, TIMEOUT.format(30), run="r2", day=2)
    assert profile.fold("r2") == [("NOOP", None)]
    profile.new_run("r3", update)
    profile.add(update, TIMEOUT.format(60), run="r3", day=3)
    assert profile.fold("r3") == HOLD
    assert _same(profile.refold("r3"))
    with contextlib.closing(connect(profile.root / "blackboard.sqlite", readonly=True)) as ro, \
            refold_board(ro, run_id="r3", fold=False) as board:
        staged = {(str(c), int(t), str(a)) for c, t, a in board.scratch.execute(
            "SELECT conv_id, turn_index, author_kind FROM events")}
    assert {(first, 0, ASSISTANT), (repeat, 0, TYPED), (update, 0, ASSISTANT)} <= staged


@pytest.mark.parametrize(("first", "second", "recorded"), [
    (ASSISTANT, TYPED, [("NOOP", "stale_restatement")]),  # typed, but older than the value
    (TYPED, ASSISTANT, HOLD),
])
def test_late_historical_import_is_reconstructed(
        profile: Profile, first: str, second: str, recorded: list[tuple]) -> None:
    newer, older = profile.convs[0], profile.convs[1]
    profile.author(newer, first)
    profile.author(older, second)
    profile.add(newer, TIMEOUT.format(60), day=9)
    profile.fold("r1")
    profile.new_run("r2", older)  # an older conversation imported after the newer decision
    profile.add(older, TIMEOUT.format(30), run="r2", day=1)
    assert profile.fold("r2") == recorded
    assert _same(profile.refold("r2"))


# -- a later import rewrites who typed a cited turn -------------------------------------------
@pytest.mark.parametrize(("first", "second", "rewritten"), [
    (TYPED, ASSISTANT, "earlier"),  # live roles would now let the suggestion replace it
    (ASSISTANT, ASSISTANT, "earlier"),  # live roles would now hold the ordinary update
    (TYPED, ASSISTANT, "own"),  # the run's own suggestion now reads as typed
    (TYPED, TYPED, "own"),  # the run's own correction now reads as a suggestion
])
def test_a_later_import_never_becomes_the_original_author(
        profile: Profile, first: str, second: str, rewritten: str) -> None:
    recorded = _two_runs(profile, first, second)
    conv, was = ((profile.convs[0], first) if rewritten == "earlier"
                 else (profile.convs[1], second))
    profile.reimport(conv, ASSISTANT if was == TYPED else TYPED)
    live = AuthorityReader(profile.db)
    (ref,) = profile.db.execute("SELECT span_ref FROM candidates WHERE conv_id = ?",
                                (conv,)).fetchone()
    run = "r1" if rewritten == "earlier" else "r2"
    assert live.cites(run, ref) == (None, True)  # rewritten: only the pin can tell
    out = profile.refold("r2")
    assert _same(out), (recorded, out)


def test_without_its_pin_a_rewritten_source_is_reported_not_guessed(profile: Profile) -> None:
    """Lost or unverifiable evidence is unclassified (conservative); the refold says so."""
    assert _two_runs(profile, ASSISTANT, ASSISTANT) == UPDATE
    profile.reimport(profile.convs[0], TYPED)
    assert _same(profile.refold("r2"))  # the verified pin still names the assistant
    lost = profile.refold("r2", projection=False)
    assert lost["decisions"]["delta"] == -1 and len(lost["supersede_edges"]["removed"]) == 1
    profile.proj.execute("UPDATE projection_evidence_turns SET turn_json = "
                         "replace(turn_json, 'assistant', 'human_typed')")
    profile.proj.commit()
    tampered = profile.refold("r2")  # a pin that no longer verifies proves nothing
    assert tampered["supersede_edges"]["removed"] == lost["supersede_edges"]["removed"]


def test_a_run_that_froze_no_revision_keeps_the_live_roles(profile: Profile) -> None:
    """Omitted revision (legacy rows): Fold and refold both read the live roles."""
    profile.db.execute("UPDATE segment_ledger SET source_rev = NULL")
    profile.db.commit()
    old, new = profile.convs[0], profile.convs[1]
    profile.author(new, ASSISTANT)
    profile.add(old, TIMEOUT.format(30), day=1)
    fold_run(profile.db, "r1")  # no pins: a pre-pin legacy run
    profile.new_run("r2", new)
    profile.add(new, TIMEOUT.format(60), run="r2", day=9)
    fold_run(profile.db, "r2")
    assert profile.db.execute("SELECT COUNT(*) FROM run_evidence_pins").fetchone()[0] == 0
    assert _same(profile.refold("r2"))
    # Unavoidable uncertainty: nothing frozen tells a later edit of such a run from its
    # original, so the refold follows the live roles as Fold would and reports the change.
    profile.db.execute("UPDATE events SET author_kind = 'assistant' WHERE conv_id = ?", (old,))
    profile.db.commit()
    changed = profile.refold("r2")
    assert changed["decisions"]["delta"] == 1 and len(changed["supersede_edges"]["added"]) == 1


# -- genuinely empty and old boards ---------------------------------------------------------
def test_a_board_without_transcripts_judges_nothing_it_cannot_see(profile: Profile) -> None:
    profile.db.execute("DELETE FROM events")
    profile.db.commit()
    old, new = profile.convs[0], profile.convs[1]
    profile.add(old, TIMEOUT.format(30), day=1)
    fold_run(profile.db, "r1")
    profile.new_run("r2", new)
    profile.add(new, TIMEOUT.format(60), run="r2", day=9)
    fold_run(profile.db, "r2")
    out = profile.refold("r2")
    assert _same(out) and out["supersede_edges"]["recorded"] == 1
    with contextlib.closing(connect(profile.root / "blackboard.sqlite", readonly=True)) as ro, \
            refold_board(ro, run_id="r2", fold=False) as board:
        assert board.staged["events"] == 0  # no role is invented


def test_an_old_board_without_pins_refolds_like_its_fold(profile: Profile) -> None:
    profile.db.execute("DROP TABLE run_evidence_pins")
    profile.db.commit()
    old, new = profile.convs[0], profile.convs[1]
    profile.author(new, ASSISTANT)
    profile.add(old, TIMEOUT.format(30), day=1)
    fold_run(profile.db, "r1")
    profile.new_run("r2", new)
    profile.add(new, TIMEOUT.format(60), run="r2", day=9)
    fold_run(profile.db, "r2")
    assert _same(profile.refold("r2"))
    assert _same(profile.refold("r2", projection=False))


def test_an_empty_run_refolds_to_nothing(profile: Profile) -> None:
    profile.new_run("r_empty")
    out = profile.refold("r_empty")
    assert _same(out) and out["candidates"] == 0 and out["decisions"]["refolded"] == 0


# -- what a refold may and may not reproduce ----------------------------------------------------
def test_a_model_proposed_decision_keeps_its_difference(profile: Profile) -> None:
    first = profile.add(profile.convs[0], TIMEOUT.format(30), day=1)
    second = profile.add(profile.convs[1], OTHER, day=2)

    def propose(_request: dict[str, Any]) -> list[dict[str, Any]]:
        return [{"kind": "ADD_DECISION", "candidate_ids": [first, second],
                 "text": f"- {TIMEOUT.format(30)}\n- {OTHER}"}]

    assert profile.fold("r1", propose=propose) == [("ADD_DECISION", None)]
    out = profile.refold("r1")
    assert out["decisions"] == {"recorded": 1, "refolded": 2, "delta": 1}
    assert out["llm_calls"] == 0


def test_the_scratch_board_holds_inputs_never_the_runs_results(profile: Profile) -> None:
    _two_runs(profile, TYPED, ASSISTANT)
    with contextlib.closing(connect(profile.root / "blackboard.sqlite", readonly=True)) as ro, \
            refold_board(ro, run_id="r2", fold=False) as board:
        scratch = board.scratch
        assert scratch.execute("SELECT COUNT(*) FROM project_folds WHERE run_id = 'r2'"
                               ).fetchone()[0] == 0
        assert scratch.execute("SELECT COUNT(*) FROM project_folds").fetchone()[0] == 1
        assert board.staged["run_evidence_pins"] == 2 and board.staged["events"] == 2


def _longer(profile: Profile, conv: str, turns: int = 6) -> None:
    """Give ``conv`` more turns: typed requests and tool results with tool details."""
    for turn in range(1, turns):
        profile.db.execute(
            "INSERT INTO events (event_id, conv_id, turn_index, author_kind, trust_tier, "
            "text_hash, char_len, meta_json) VALUES (?, ?, ?, ?, 'UNTRUSTED_TOOL_OR_WEB', ?, 9, "
            "'{\"exit_code\": 1}')",
            (f"ev-{conv}-{turn}", conv, turn, "tool_result" if turn % 2 else TYPED,
             hashlib.sha256(f"{conv}{turn}".encode()).hexdigest()))
    profile.db.commit()


def test_only_roles_of_cited_turns_are_staged(profile: Profile) -> None:
    """No text digest, tool detail or uncited turn reaches the scratch board."""
    conv = profile.convs[0]
    _longer(profile, conv)
    profile.add(conv, TIMEOUT.format(30), day=1, turn=4)
    profile.fold("r1")
    with contextlib.closing(connect(profile.root / "blackboard.sqlite", readonly=True)) as ro, \
            refold_board(ro, run_id="r1", fold=False) as board:
        rows = board.scratch.execute(
            "SELECT turn_index, author_kind, text_hash, meta_json, char_len FROM events "
            "WHERE conv_id = ? ORDER BY turn_index", (conv,)).fetchall()
    assert [tuple(r) for r in rows] == [(4, TYPED, "", "{}", 0)]
    assert _same(profile.refold("r1"))


def test_a_vanished_cited_turn_stays_unclassified_as_in_fold(profile: Profile) -> None:
    """A later import that dropped the cited turn still leaves a (rewritten) transcript."""
    old, new = profile.convs[0], profile.convs[1]
    _longer(profile, old)
    profile.author(new, ASSISTANT)
    profile.add(old, TIMEOUT.format(30), day=1, turn=4)
    fold_run(profile.db, "r1")  # no pin: nothing but the transcript can tell who typed it
    profile.new_run("r2", new)
    profile.add(new, TIMEOUT.format(60), run="r2", day=9)
    fold_run(profile.db, "r2")
    profile.reimport(old, TYPED)
    profile.db.execute("DELETE FROM events WHERE conv_id = ? AND turn_index >= 3", (old,))
    profile.db.commit()
    (ref,) = profile.db.execute("SELECT span_ref FROM candidates WHERE conv_id = ?",
                                (old,)).fetchone()
    assert AuthorityReader(profile.db).cites("r1", ref) == (None, True)
    with contextlib.closing(connect(profile.root / "blackboard.sqlite", readonly=True)) as ro, \
            refold_board(ro, run_id="r2", fold=False) as board:
        assert AuthorityReader(board.scratch).cites("r1", ref) == (None, True)
        assert board.scratch.execute("SELECT turn_index FROM events WHERE conv_id = ?",
                                     (old,)).fetchall()[0][0] == 0  # the transcript marker
    assert _same(profile.refold("r2"))  # held then (typed), unclassified now: still held


def _citations(conn: Any) -> list[tuple[str, str]]:
    return [(str(r), str(s)) for r, s in conn.execute(
        "SELECT run_id, span_ref FROM candidates ORDER BY candidate_id")]


@pytest.mark.parametrize("case", ["reimported", "truncated", "legacy", "no_transcript"])
def test_scratch_and_live_readers_agree_on_every_citation(profile: Profile, case: str) -> None:
    """The reconstruction itself: one reader, the same answer from scratch as from live."""
    for conv in profile.convs[:4]:
        _longer(profile, conv)

    def fold(run: str) -> None:
        if case == "legacy":  # froze no revision and pinned nothing
            fold_run(profile.db, run)
        else:
            profile.fold(run)

    if case == "legacy":
        profile.db.execute("UPDATE segment_ledger SET source_rev = NULL")
        profile.db.commit()
    for i, conv in enumerate(profile.convs[:4]):
        profile.author(conv, ASSISTANT if i % 2 else TYPED)
        profile.add(conv, TIMEOUT.format(30 + i), day=1 + i, turn=2 * (i % 3))
    fold("r1")
    profile.new_run("r2", *profile.convs[4:6])
    for i, conv in enumerate(profile.convs[4:6]):
        profile.add(conv, OTHER.replace("nightly", f"stage{i}"), run="r2", day=9 + i)
    fold("r2")
    if case in ("reimported", "truncated", "legacy"):
        profile.reimport(profile.convs[0], ASSISTANT)
        profile.reimport(profile.convs[1], TYPED)
    if case == "truncated":
        profile.db.execute("DELETE FROM events WHERE conv_id = ? AND turn_index > 0",
                           (profile.convs[2],))
    if case == "no_transcript":
        profile.db.execute("DELETE FROM events")
    profile.db.commit()
    with contextlib.ExitStack() as stack:
        ro = stack.enter_context(contextlib.closing(
            connect(profile.root / "blackboard.sqlite", readonly=True)))
        proj = stack.enter_context(contextlib.closing(
            connect(profile.root / "projection.sqlite", readonly=True)))
        board = stack.enter_context(refold_board(ro, run_id="r2", proj=proj, fold=False))
        cited = _citations(board.scratch)
        assert len(cited) == 6
        for pinned in (proj, None):
            live, scratch = AuthorityReader(ro, pinned), AuthorityReader(board.scratch, pinned)
            assert [scratch.cites(r, s) for r, s in cited] == [live.cites(r, s) for r, s in cited]


def test_broad_refolds_read_roles_in_conversation_chunks(
        profile: Profile, monkeypatch: pytest.MonkeyPatch) -> None:
    for i, conv in enumerate(profile.convs):
        profile.author(conv, ASSISTANT if i % 2 else TYPED)
        profile.add(conv, f"Check subsystem s{i}q with src/p{i}q.py before publishing "
                          f"package{i}q after integration job{i}q completes.", day=1 + i % 9)
    profile.fold("r1")
    whole = profile.refold("r1")
    assert _same(whole)
    monkeypatch.setattr(replay_fold, "_CHUNK", 5)
    reads: list[str] = []
    with contextlib.closing(connect(profile.root / "blackboard.sqlite", readonly=True)) as ro:
        ro.set_trace_callback(reads.append)
        chunked = refold_run(ro, run_id="r1")
    assert {k: v for k, v in chunked.items() if k != "elapsed_ms"} == {
        k: v for k, v in whole.items() if k != "elapsed_ms"}
    role_reads = [s for s in reads if "JOIN events" in s or "FROM events" in s]
    assert len(role_reads) == 3  # 12 conversations in chunks of 5, never one per candidate


def test_refold_never_writes_the_profile(profile: Profile) -> None:
    _two_runs(profile, TYPED, ASSISTANT)
    profile.reimport(profile.convs[0], ASSISTANT)
    profile.db.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    profile.proj.execute("PRAGMA wal_checkpoint(TRUNCATE)")

    def digest() -> dict[str, str]:  # a reader may only touch SQLite's shared-memory index
        return {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in sorted(profile.root.iterdir())
                if p.is_file() and not p.name.endswith("-shm")}

    before = digest()
    assert _same(profile.refold("r2"))
    assert digest() == before
    assert profile.db.execute("SELECT COUNT(*) FROM project_folds WHERE run_id = 'r2'"
                              ).fetchone()[0] == 1
