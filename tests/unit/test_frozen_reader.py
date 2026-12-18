"""``frozen_reader``: many ``aitopsy show --run`` proofs, each exactly the public one.

Generated Claude Code sessions in two workspaces are planned with no inference backend, so
every run pins the versions it froze. One reader reopens citations of both projects, of two
runs and for every lane, and answers exactly as a separate ``show_run`` call does (the same
JSON, the same refusal) while it reads the withdrawal index once for an unchanged board.
Every change made through another connection reaches the very next answer -- a withdrawal
between or during proofs, a stricter lane, a decision floor, a removed pin, an edited pinned
turn, a configuration change, a replaced file and a sealed copy that became live -- and
evidence that keeps changing is refused as busy. A missing or unreadable file and a closed
reader leave no connection open. ``review-signals`` and ``review-repeats`` reopen a page
through one reader with unchanged output and drop what a mid-page withdrawal revokes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sqlite3
import stat
from collections.abc import Callable, Iterator
from contextlib import ExitStack, closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
from proposal_fixtures import Cli, isolate, make_cli
from repeat_fixtures import REQUEST, session, write
from signal_fixtures import PERSONAL, Profile, claude

from aitopsy.board.connection import connect, immediate
from aitopsy.board.readonly import LIVE, SEALED, access_of
from aitopsy.board.suppressions import SuppressionIndex, record_evidence
from aitopsy.cli import CommandContext
from aitopsy.commands import show_frozen
from aitopsy.commands.show_frozen import ATTEMPTS, OpenRef, frozen_reader, show_run
from aitopsy.config import load_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.errors import AitopsyError
from aitopsy.evidence.provenance import project_key_for_path
from aitopsy.paths import AppPaths

NOW = "2026-04-30T12:00:00Z"
CANARY = "FROZEN_READER_REASONING_CANARY"
posix_user = pytest.mark.skipif(
    os.name != "posix" or os.geteuid() == 0, reason="POSIX permission bits (root ignores them)")
Outcome = tuple[Any, ...]


def _turns(n: int) -> list[tuple[str, Any]]:
    """Prose, reasoning, a command, its failing output, a personal statement and a fix."""
    budget = 40 + n
    return [
        ("user", f"Raise the retry budget in src/svc{n}/retry.py to {budget} attempts for "
                 "the nightly import."),
        ("assistant", [{"type": "thinking", "thinking": CANARY},
                       {"type": "text", "text": f"I will run tests/test_retry{n}.py first."}]),
        ("assistant", [{"type": "tool_use", "id": f"toolu_{n}", "name": "Bash",
                        "input": {"command": f"pytest -q tests/test_retry{n}.py"}}]),
        ("user", [{"type": "tool_result", "tool_use_id": f"toolu_{n}", "is_error": True,
                   "content": f"AssertionError: budget {budget} != 30"}]),
        ("user", PERSONAL),
        ("assistant", f"I updated src/svc{n}/retry.py so the budget is {budget} attempts."),
    ]


@dataclass
class Fixture:
    """Sessions 1 (orchard) and 2 (quay) frozen by run ``first``; 3 (orchard) by ``second``."""

    cli: Cli
    ctx: CommandContext
    keys: dict[int, str]
    runs: dict[str, str]
    convs: dict[int, str]
    refs: dict[int, list[str]]

    @property
    def state(self) -> Path:
        return self.cli.state

    def args(self, n: int, turn: int, *, run: str = "first", project: str | None = None,
             lane: str | None = None) -> argparse.Namespace:
        return argparse.Namespace(span_ref=self.refs[n][turn], run_id=self.runs.get(run, run),
                                  project=project or self.keys[n], lane=lane)

    def public(self, args: argparse.Namespace) -> dict[str, Any]:
        return show_run(args, self.ctx)

    def pin(self, run: str, n: int) -> str:
        rows = self.cli.query("SELECT pin_hash FROM run_evidence_pins WHERE run_id = ? AND "
                              "conv_id = ?", (self.runs[run], self.convs[n]))
        return str(rows[0][0])


def _fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Fixture:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    places = {1: "orchard", 2: "quay", 3: "orchard"}
    for n, place in places.items():
        (root / "work" / place).mkdir(parents=True, exist_ok=True)
        claude(root / ("second" if n == 3 else "first"), n, _turns(n), root / "work" / place,
               day=n)
    runs = {name: str(cli("plan-run", "--root", str(root / name))["plan_id"])
            for name in ("first", "second")}
    convs = {}
    for n in places:
        digest = hashlib.sha256(_turns(n)[0][1].encode("utf-8")).hexdigest()
        (row,) = cli.query("SELECT DISTINCT conv_id FROM events WHERE text_hash = ?", (digest,))
        convs[n] = str(row[0])
    with closing(sqlite3.connect(f"{(cli.state / 'projection.sqlite').as_uri()}?mode=ro",
                                 uri=True)) as proj:
        refs = {n: [str(r[0]) for r in proj.execute(
            "SELECT span_ref FROM projection_turns WHERE conv_id = ? ORDER BY turn_index",
            (conv,))] for n, conv in convs.items()}
    paths = AppPaths(cli.state, root / "config.toml", root / "cache")
    keys = {n: str(project_key_for_path(str(root / "work" / place)))
            for n, place in places.items()}
    return Fixture(cli, CommandContext(paths, load_config(paths.config_file), True), keys,
                   runs, convs, refs)


def _outcome(call: Callable[[argparse.Namespace], dict[str, Any]],
             args: argparse.Namespace) -> Outcome:
    """What a reader answers: the shown JSON, or the refusal's class and full payload."""
    try:
        return ("shown", call(args))
    except AitopsyError as exc:
        return ("refused", type(exc).__name__, exc.to_dict())


def _rule(outcome: Outcome) -> str | None:
    return outcome[2]["details"].get("rule") if outcome[0] == "refused" else None


@contextmanager
def _writer(board: Path) -> Iterator[sqlite3.Connection]:
    """Another writable connection committing one transaction (another process's view)."""
    with closing(connect(board)) as db, immediate(db):
        yield db


@contextmanager
def _projection(fx: Fixture) -> Iterator[sqlite3.Connection]:
    """Another connection committing one change to the projection (journal mode kept)."""
    with closing(sqlite3.connect(fx.state / "projection.sqlite")) as db, db:
        yield db


def _decide(fx: Fixture, n: int, payload: dict[str, Any]) -> None:
    """An active decision of session ``n``'s project citing its first turn."""
    key, did = fx.keys[n], f"decision-{n}"
    with _writer(fx.cli.board) as db:
        (seq,) = db.execute("SELECT COALESCE(MAX(seq), -1) + 1 FROM project_folds WHERE "
                            "project_key = ?", (key,)).fetchone()
        db.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                   "span_refs_json, created_at) VALUES (?, ?, 'Keep the retry budget.', ?, ?)",
                   (did, key, json.dumps([fx.refs[n][0]]), NOW))
        db.execute("INSERT INTO project_folds (project_key, seq, op_kind, new_id, payload_json, "
                   "created_at) VALUES (?, ?, 'ADD_DECISION', ?, ?, ?)",
                   (key, seq, did, json.dumps(payload), NOW))


def _record(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, sqlite3.Connection]]:
    """Every connection the reader opens, by file name."""
    opened: list[tuple[str, sqlite3.Connection]] = []
    real = show_frozen.connect

    def connect_and_record(path: Any, *, readonly: bool = False) -> sqlite3.Connection:
        conn = real(path, readonly=readonly)
        opened.append((Path(path).name, conn))
        return conn

    monkeypatch.setattr(show_frozen, "connect", connect_and_record)
    return opened


def _still_open(opened: list[tuple[str, sqlite3.Connection]]
                ) -> list[tuple[str, sqlite3.Connection]]:
    def alive(conn: sqlite3.Connection) -> bool:
        try:
            conn.execute("SELECT 1")
        except sqlite3.ProgrammingError:  # closed
            return False
        return True

    return [(name, conn) for name, conn in opened if alive(conn)]


def _withdraw_during_first_proof(monkeypatch: pytest.MonkeyPatch, board: Path,
                                 conv: str) -> list[bool]:
    """Another process withdraws ``conv`` right after the first proof read its pin."""
    fired: list[bool] = []
    resolve = show_frozen.resolve_run_span

    def resolve_then_withdraw(*args: Any, **kwargs: Any) -> Any:
        resolved = resolve(*args, **kwargs)
        if not fired:
            fired.append(True)
            with _writer(board) as db:
                record_evidence(db, conv, reason="OPERATOR_RETRACT")
        return resolved

    monkeypatch.setattr(show_frozen, "resolve_run_span", resolve_then_withdraw)
    return fired


def _count_readers(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """The calls made through each reader a command opens (one entry per reader)."""
    calls: list[int] = []

    @contextmanager
    def counted(ctx: CommandContext) -> Iterator[Callable[[argparse.Namespace], Any]]:
        calls.append(0)
        slot = len(calls) - 1
        with frozen_reader(ctx) as open_ref:
            def counting(args: argparse.Namespace) -> Any:
                calls[slot] += 1
                return open_ref(args)

            yield counting

    monkeypatch.setattr(show_frozen, "frozen_reader", counted)
    return calls


def _one_reader_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    """The former behaviour: every reopening opens its own files, index and ledger."""

    @contextmanager
    def separate(ctx: CommandContext) -> Iterator[Callable[[argparse.Namespace], Any]]:
        def one(args: argparse.Namespace) -> Any:
            with frozen_reader(ctx) as open_ref:
                return open_ref(args)

        yield one

    monkeypatch.setattr(show_frozen, "frozen_reader", separate)


def _loads() -> Any:
    return patch.object(SuppressionIndex, "load", wraps=SuppressionIndex.load)


@pytest.mark.parametrize("explicit", [True, False])
def test_live_show_checks_both_the_message_and_repeats_on_one_index(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, explicit: bool,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    target = fx.args(1, 0)
    scope = ["--project", target.project] if explicit else []
    with _loads() as loads:
        result = fx.cli("show", target.span_ref, *scope)
    assert result["text"] == fx.public(target)["text"]
    assert loads.call_count == 1


# -- the same proof as the terminal, for any mix of citations -------------------------------
def test_one_reader_answers_like_show_run_for_mixed_projects_runs_and_lanes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    other = {1: fx.keys[2], 2: fx.keys[1], 3: fx.keys[2]}
    cases = [fx.args(n, turn, run=run, project=project, lane=lane)
             for n in (1, 2, 3) for turn in range(len(fx.refs[n]))
             for run in ("first", "second") for project in (None, other[n])
             for lane in (None, "cloud", "local_only")]
    first = fx.runs["first"]
    cases += [fx.args(1, 0, run="run_missing"), fx.args(2, 0, project="__unknown__"),
              argparse.Namespace(span_ref="canonical:doc@abcdef12", run_id=first,
                                 project=fx.keys[1], lane=None),
              argparse.Namespace(span_ref=fx.refs[1][0], run_id=first, project=None, lane=None),
              argparse.Namespace(span_ref=fx.refs[1][0], run_id="", project=fx.keys[1],
                                 lane=None),
              argparse.Namespace(span_ref="not-a-ref", run_id=first, project=fx.keys[1],
                                 lane=None)]
    public = [_outcome(fx.public, args) for args in cases]
    with _loads() as loads, frozen_reader(fx.ctx) as open_ref:
        batch = [_outcome(open_ref, args) for args in cases]
    assert batch == public
    assert loads.call_count == 1  # one withdrawal index for the whole unchanged board
    shown = [o[1] for o in public if o[0] == "shown"]
    assert {(s["project_id"], s["run_id"]) for s in shown} == {
        (fx.keys[1], first), (fx.keys[2], first), (fx.keys[1], fx.runs["second"])}
    assert {s["lane_source"] for s in shown} == {"default", "explicit"}
    assert {s["evidence"] for s in shown} == {"pinned"}
    assert {"evidence.hidden", "evidence.unlinked", "projection.compartment_conflict",
            "unknown_run"} <= {_rule(o) for o in public}
    assert CANARY not in json.dumps(batch)


# -- every change reaches the very next answer ----------------------------------------------
def test_a_withdrawal_by_another_connection_reaches_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    cases = [fx.args(1, 0, lane="local_only"), fx.args(1, -1, lane="local_only"),
             fx.args(2, 0, lane="local_only")]
    with frozen_reader(fx.ctx) as open_ref:
        assert [_outcome(open_ref, a) for a in cases] == [("shown", fx.public(a)) for a in cases]
        with _writer(fx.cli.board) as db:
            assert record_evidence(db, fx.convs[1], 0, 0, reason="OPERATOR_RETRACT")
        answers = [_outcome(open_ref, a) for a in cases]
        assert answers == [_outcome(fx.public, a) for a in cases]
        assert [_rule(a) for a in answers] == ["evidence.withdrawn", None, None]
        with _writer(fx.cli.board) as db:  # the whole conversation this time
            assert record_evidence(db, fx.convs[2], reason="PROJECT_STOPPED")
        assert _rule(_outcome(open_ref, cases[2])) == "evidence.withdrawn"
        assert _outcome(open_ref, cases[1]) == answers[1]


def test_a_change_during_a_proof_proves_again_or_refuses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    writes: list[Callable[[sqlite3.Connection], Any]] = []
    resolve = show_frozen.resolve_run_span

    def resolve_then_write(*args: Any, **kwargs: Any) -> Any:
        resolved = resolve(*args, **kwargs)
        if writes:  # another process commits right after this proof read its pin
            with _writer(fx.cli.board) as db:
                writes.pop(0)(db)
        return resolved

    monkeypatch.setattr(show_frozen, "resolve_run_span", resolve_then_write)
    target, other = fx.args(1, 0), fx.args(2, -1)
    with frozen_reader(fx.ctx) as open_ref:
        expected = open_ref(target)
        writes.append(lambda db: record_evidence(db, fx.convs[2], 1, 1, reason="NOISE_COHORT"))
        with _loads() as loads:
            assert open_ref(target) == expected  # an unrelated change: proven again, afresh
        assert loads.call_count == 1 and not writes
        writes.append(lambda db: record_evidence(db, fx.convs[1], 0, 0,
                                                 reason="OPERATOR_RETRACT"))
        refused = _outcome(open_ref, target)  # its own withdrawal: never the stale answer
        assert _rule(refused) == "evidence.withdrawn" and not writes
        assert refused == _outcome(fx.public, target)
        bump = "UPDATE runs SET tokens_spent = tokens_spent + 1"
        writes.extend([lambda db: db.execute(bump)] * ATTEMPTS)
        busy = _outcome(open_ref, other)  # changes during every proof: a clear refusal
        assert (busy[1], _rule(busy), busy[2]["exit_code"]) == (
            "BoardBusyError", "evidence.changed", 5)
        assert not writes
        assert _outcome(open_ref, other) == _outcome(fx.public, other)
        assert _outcome(open_ref, other)[0] == "shown"


def test_a_refusal_the_caller_keeps_never_pins_an_old_snapshot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    target = fx.args(1, 0)
    hidden = next(fx.args(1, t) for t in range(len(fx.refs[1]))
                  if _rule(_outcome(fx.public, fx.args(1, t))) == "evidence.hidden")
    real = show_frozen._visible

    def visible_with_a_cursor(board: sqlite3.Connection, *args: Any, **kwargs: Any) -> None:
        held = board.execute("SELECT turn_index FROM events")  # half-read when it refuses
        held.fetchone()
        real(board, *args, **kwargs)

    monkeypatch.setattr(show_frozen, "_visible", visible_with_a_cursor)
    kept: list[AitopsyError] = []
    with frozen_reader(fx.ctx) as open_ref:
        assert open_ref(target)["verified"]
        try:
            open_ref(hidden)
        except AitopsyError as exc:
            kept.append(exc)  # the caller keeps the refusal and everything it references
        with _writer(fx.cli.board) as db:
            assert record_evidence(db, fx.convs[1], 0, 0, reason="OPERATOR_RETRACT")
        assert _rule(_outcome(open_ref, target)) == "evidence.withdrawn"
    assert kept[0].details["rule"] == "evidence.hidden"


def test_relabels_removed_pins_and_edited_turns_reach_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    one, two = fx.args(1, 0, lane="local_only"), fx.args(2, 0, lane="local_only")
    three = fx.args(3, 0, run="second")
    with frozen_reader(fx.ctx) as open_ref:

        def answer(args: argparse.Namespace) -> Outcome:
            got = _outcome(open_ref, args)
            assert got == _outcome(fx.public, args)
            return got

        assert [answer(a)[0] for a in (one, two, three)] == ["shown"] * 3
        with _projection(fx) as proj:  # a stricter live lane
            proj.execute("UPDATE projection_turns SET privacy_lane = 'private' WHERE "
                         "conv_id = ?", (fx.convs[1],))
        assert answer(one)[0] == "refused"
        assert answer(fx.args(1, 0))[1]["privacy_lane"] == "private"
        _decide(fx, 2, {"floor_lane": "private"})  # a decision floor on the board
        assert _rule(answer(two)) == "lane.effective"
        assert answer(three)[1]["evidence"] == "pinned"
        with _writer(fx.cli.board) as db:  # the run's pin removed
            db.execute("DELETE FROM run_evidence_pins WHERE run_id = ? AND conv_id = ?",
                       (fx.runs["second"], fx.convs[3]))
        assert answer(three)[1]["evidence"] == "frozen_live"
        pin = fx.pin("first", 2)
        assert answer(fx.args(2, -1))[0] == "shown"
        with _projection(fx) as proj:  # an edited pinned turn
            proj.execute("UPDATE projection_evidence_turns SET turn_json = replace(turn_json, "
                         "'retry', 'rerun') WHERE pin_hash = ?", (pin,))
        assert answer(fx.args(2, -1))[1] == "InvariantError"


def test_configuration_changes_reach_the_next_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    target, other = fx.args(1, 0, lane="local_only"), fx.args(2, 0, lane="local_only")
    _decide(fx, 1, {"buckets": ["general_dev"]})  # a cloud floor by default
    privacy = fx.ctx.config.privacy
    with frozen_reader(fx.ctx) as open_ref:
        assert _outcome(open_ref, target)[0] == "shown"
        privacy.bucket_floors["general_dev"] = "private"  # the board itself is unchanged
        floored = _outcome(open_ref, target)
        assert _rule(floored) == "lane.effective" and floored == _outcome(fx.public, target)
        privacy.bucket_floors["general_dev"] = "cloud"
        assert _outcome(open_ref, target) == ("shown", fx.public(target))
        privacy.restricted_terms.append("orchard")
        restricted = _outcome(open_ref, target)
        assert _rule(restricted) == "evidence.withdrawn"
        assert restricted == _outcome(fx.public, target)
        assert _outcome(open_ref, other) == ("shown", fx.public(other))


@contextmanager
def _across_file_change(fx: Fixture, target: argparse.Namespace, change: Callable[[], object]
                        ) -> Iterator[tuple[OpenRef, dict[str, Any]]]:
    """Keep the original reader when the filesystem permits replacing an open file."""
    with ExitStack() as stack:
        open_ref = stack.enter_context(frozen_reader(fx.ctx))
        shown = open_ref(target)
        assert shown == fx.public(target)
        try:
            change()
        except PermissionError as exc:
            if os.name != "nt" or exc.winerror not in (5, 32):
                raise
            # Windows can deny the rename while SQLite holds a handle. The
            # original is still readable. Closing must release the file.
            assert open_ref(target) == shown
            stack.close()
            assert _rule(_outcome(open_ref, target)) == "reader.closed"
            change()
            open_ref = stack.enter_context(frozen_reader(fx.ctx))
        yield open_ref, shown


def test_a_replaced_projection_file_is_reopened_before_the_next_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    target, other = fx.args(1, 0), fx.args(2, 0)
    path, copy, pin = fx.state / "projection.sqlite", tmp_path / "copy.sqlite", fx.pin("first", 1)
    with closing(sqlite3.connect(path)) as source, closing(sqlite3.connect(copy)) as dest:
        source.backup(dest)
        with dest:
            dest.execute("DELETE FROM projection_evidence_turns WHERE pin_hash = ?", (pin,))
            dest.execute("DELETE FROM projection_evidence_versions WHERE pin_hash = ?", (pin,))
    with _across_file_change(fx, target, lambda: os.replace(copy, path)) as (open_ref, _):
        replaced = _outcome(open_ref, target)
        assert replaced[1] == "InvariantError" and replaced == _outcome(fx.public, target)
        assert _outcome(open_ref, other) == ("shown", fx.public(other))


@posix_user
def test_a_sealed_copy_that_becomes_live_is_reopened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    target = fx.args(1, 0)
    opened = _record(monkeypatch)
    for name in ("blackboard.sqlite", "projection.sqlite"):  # closed cleanly, no sidecars
        with closing(sqlite3.connect(fx.state / name)) as db:
            db.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchall()
    modes = {p: stat.S_IMODE(p.lstat().st_mode) for p in [fx.state, *fx.state.rglob("*")]}
    for item in modes:
        item.chmod(0o500 if item.is_dir() else 0o400)

    def board_access() -> list[str | None]:
        return [access_of(c) for name, c in _still_open(opened) if name == "blackboard.sqlite"]

    try:
        with frozen_reader(fx.ctx) as open_ref:
            assert open_ref(target) == fx.public(target)
            assert board_access() == [SEALED]
            for item, mode in modes.items():
                item.chmod(mode)
            with _writer(fx.cli.board) as db:  # a withdrawal the sealed copy cannot see
                record_evidence(db, fx.convs[1], 0, 0, reason="OPERATOR_RETRACT")
            refused = _outcome(open_ref, target)
            assert _rule(refused) == "evidence.withdrawn"
            assert refused == _outcome(fx.public, target)
            assert board_access() == [LIVE]
    finally:
        for item, mode in modes.items():
            item.chmod(mode)


def test_missing_or_unreadable_files_and_a_closed_reader_leave_nothing_open(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    fx = _fixture(tmp_path, monkeypatch)
    target = fx.args(1, 0)
    opened = _record(monkeypatch)
    nowhere = CommandContext(AppPaths(tmp_path / "absent", fx.ctx.paths.config_file,
                                      tmp_path / "absent-cache"), fx.ctx.config, True)
    with frozen_reader(nowhere) as open_ref:  # no evidence yet: each call refused, as show_run
        missing = _outcome(open_ref, target)
        assert missing[1] == "UsageError"
        assert missing == _outcome(lambda a: show_run(a, nowhere), target)
    assert not opened
    path, aside, noise = (fx.state / "projection.sqlite", tmp_path / "projection.aside",
                          tmp_path / "noise")
    with _across_file_change(fx, target, lambda: path.rename(aside)) as (open_ref, shown):
        gone = _outcome(open_ref, target)
        assert gone[1] == "UsageError" and gone == _outcome(fx.public, target)
        assert not _still_open(opened)
        noise.write_bytes(b"not a database, only noise " * 200)
        os.replace(noise, path)
        with pytest.raises(sqlite3.DatabaseError) as broken:
            open_ref(target)
        with pytest.raises(sqlite3.DatabaseError) as expected:
            fx.public(target)
        assert str(broken.value) == str(expected.value)
        assert not _still_open(opened)  # the board opened before it was closed again
        os.replace(aside, path)
        assert open_ref(target) == shown == fx.public(target)
        assert sorted(name for name, _ in _still_open(opened)) == [
            "blackboard.sqlite", "projection.sqlite"]
    assert not _still_open(opened)
    count = len(opened)
    closed = _outcome(open_ref, target)
    assert (closed[1], _rule(closed)) == ("UsageError", "reader.closed")
    assert len(opened) == count


# -- review pages reopen through one reader --------------------------------------------------
def test_a_review_signals_page_reopens_every_excerpt_through_one_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    profile = Profile(tmp_path, monkeypatch)
    for i in range(8):
        claude(profile.home, i, [("user", f"The nightly reports use month{i} in "
                                          f"src/period{i}.py to calculate the August 2026 "
                                          "billing cycle.")], profile.work, day=i + 1)
    run = profile.plan()
    page = ("--project", profile.key, "--run", run, "--limit")
    readers = _count_readers(monkeypatch)
    with _loads() as small:
        few = profile.signals(*page, "2")
    with _loads() as large:
        many = profile.signals(*page, "8")
    assert [len(few["items"]), len(many["items"])] == [2, 8] and many["items"][:2] == few["items"]
    assert readers == [2, 8]  # one reader per page, one proof per excerpt
    assert large.call_count == small.call_count  # the index is read once, whatever the page
    _one_reader_per_call(monkeypatch)
    with _loads() as separate:
        assert profile.signals(*page, "8") == many  # exactly what per-excerpt readers print
    assert separate.call_count - large.call_count == 8 - 1
    monkeypatch.setattr(show_frozen, "frozen_reader", frozen_reader)
    last = SpanRef.parse(many["items"][-1]["span_ref"]).conv_id
    fired = _withdraw_during_first_proof(monkeypatch, profile.cli.board, last)
    revoked = profile.signals(*page, "8")
    assert fired and revoked["items"] == many["items"][:-1]
    assert revoked["refused_on_reopen"] == 1


def test_a_review_repeats_page_reopens_its_evidence_through_one_reader(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    root = isolate(monkeypatch, tmp_path)
    cli = make_cli(root, mode="none")
    work = root / "work" / "catalog"
    for n in range(6):
        write(root / "sources", "claude", n, session(n, REQUEST), work)
    cli("plan-run", "--root", str(root / "sources"))
    key = str(project_key_for_path(str(work)))
    readers = _count_readers(monkeypatch)
    with _loads() as loads:
        data = cli("review-repeats", "--project", key)
    (group,) = data["groups"]
    assert (group["independent_sessions"], len(group["evidence"])) == (6, 3)
    assert readers == [3]
    _one_reader_per_call(monkeypatch)
    with _loads() as separate:
        assert cli("review-repeats", "--project", key) == data
    assert separate.call_count - loads.call_count == 3 - 1
    monkeypatch.setattr(show_frozen, "frozen_reader", frozen_reader)
    refs = [e["span_ref"] for e in group["evidence"]]
    fired = _withdraw_during_first_proof(monkeypatch, cli.board,
                                         SpanRef.parse(refs[1]).conv_id)
    revoked = cli("review-repeats", "--project", key)
    (left,) = revoked["groups"]
    assert fired and revoked["counts"]["evidence_refused"] == 1
    assert left["independent_sessions"] == 5 and len(left["evidence"]) == 3
    assert refs[1] not in [e["span_ref"] for e in left["evidence"]]
    assert [e["span_ref"] for e in left["evidence"]][:2] == [refs[0], refs[2]]
