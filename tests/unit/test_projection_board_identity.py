"""Live readers never pair a refreshed conversation's turns with another version's labels.

Synthetic sessions only, each in a disposable profile with an explicit ``--root``,
``--state-dir`` and ``--config``. ``projection.sqlite`` and ``blackboard.sqlite`` are two
files, so a refresh that moves turns (an earlier turn removed, a turn inserted ahead, two
turns swapped) must neither collide with itself nor leave one file on another version than
the other: an interrupted import keeps both on the previous version, a profile an earlier
release left mismatched (projection ahead) or a crash between the two commits (projection
behind) withholds the affected turns from ``search``, ``show``, the MCP tools and the
project menu until an import completes, and a reader that straddles a concurrent import
never judges a new turn by an older snapshot's withdrawals. Healthy neighbours, appends,
repeated scans and earlier frozen citations keep working.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sqlite3
import uuid
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from aitopsy.cli import run as cli_run
from aitopsy.config import load_config
from aitopsy.domain.evidence import SpanRef
from aitopsy.evidence.projection_identity import text_digest
from aitopsy.mcp import search as msearch
from aitopsy.mcp import tools
from aitopsy.mcp.scope import bind
from aitopsy.mcp.server import open_context
from aitopsy.paths import AppPaths
from aitopsy.pipeline.prompts import parse_data_block

SUN = "Retain the sunflower export as plain text in src/sunflower.py for the weekly shop report."
NUT = "Use src/nutshell.py for assembling the annual vendor tax summaries before distribution."
MAR = "Keep the mariner documentation in src/mariner.py concise for the next release."
FIR = "Keep the firneedle bundles in src/ledger.py available for offline reconciliation."
DRIFT = "The UI preview for src/driftwood.html includes the finalized purple layout on tablets."
PULL = '[inference]\nmode = "work_pull"\nworker_lane = "local_only"\n'

Turn = tuple[str, str, str]  # (native message id, timestamp, text)
T_FIR: Turn = ("fir", "2026-03-19T13:02:00Z", FIR)  # sorts ahead of every other turn
T_SUN: Turn = ("a0", "2026-03-19T13:03:00Z", SUN)
T_NUT: Turn = ("a1", "2026-03-19T13:03:01Z", NUT)
T_DRIFT: Turn = ("drift", "2026-03-19T13:05:00Z", DRIFT)
STOP = ("CREATE TRIGGER stop_ingest BEFORE INSERT ON events "
        "BEGIN SELECT RAISE(ABORT, 'synthetic interruption'); END")


def _sid(name: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, f"aitopsy-identity-{name}"))


def _write(home: Path, name: str, turns: Sequence[Turn], cwd: Path) -> None:
    folder = home / ".claude" / "projects" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    rows = [{"uuid": mid, "sessionId": _sid(name), "cwd": str(cwd), "type": "user",
             "timestamp": stamp, "message": {"role": "user", "content": text}}
            for mid, stamp, text in turns]
    (folder / f"{_sid(name)}.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def _raw(root: Path, *args: str) -> tuple[int, dict[str, Any]]:
    out = io.StringIO()
    argv = ["--json", "--state-dir", str(root / "state"), "--config", str(root / "config.toml"),
            *args]
    with contextlib.redirect_stderr(io.StringIO()):
        code = cli_run(argv, out=out)
    return code, json.loads(out.getvalue())


def _cli(root: Path, *args: str, code: int = 0) -> dict[str, Any]:
    got, reply = _raw(root, *args)
    assert got == code, (args, reply)
    return reply["data"] if code == 0 else reply


@contextlib.contextmanager
def _db(path: Path, *, write: bool = False) -> Iterator[sqlite3.Connection]:
    uri = path.as_uri() + ("" if write else "?mode=ro")
    with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
        yield conn
        if write:
            conn.commit()


_SIDECARS = ("", "-wal", "-shm", "-journal")


def _copy(name: str, src: Path, dst: Path) -> None:
    """Copy one closed SQLite file with its sidecars (a missing sidecar stays missing)."""
    for suffix in _SIDECARS:
        (dst / f"{name}{suffix}").unlink(missing_ok=True)
        if (src / f"{name}{suffix}").exists():
            shutil.copy2(src / f"{name}{suffix}", dst / f"{name}{suffix}")


@dataclass(slots=True)
class Profile:
    root: Path
    home: Path
    cwd: Path
    alpha: str  # the conversation that changes
    beta: str  # an unrelated neighbour in the same project
    project: str
    first: str  # the plan recorded before the transcript changed

    @property
    def state(self) -> Path:
        return self.root / "state"

    def write(self, *turns: Turn) -> None:
        _write(self.home, "alpha", turns, self.cwd)

    def plan(self) -> dict[str, Any]:
        return _cli(self.root, "plan-run", "--root", str(self.home))

    def rows(self, conv: str | None = None) -> list[tuple[int, str, str]]:
        with _db(self.state / "projection.sqlite") as db:
            return [(int(a), str(b), str(c)) for a, b, c in db.execute(
                "SELECT turn_index, event_id, text FROM projection_turns WHERE conv_id = ? "
                "ORDER BY turn_index", (conv or self.alpha,))]

    def events(self, conv: str | None = None) -> list[tuple[int, str, str]]:
        with _db(self.state / "blackboard.sqlite") as db:
            return [(int(a), str(b), str(c)) for a, b, c in db.execute(
                "SELECT turn_index, event_id, text_hash FROM events WHERE conv_id = ? "
                "ORDER BY turn_index", (conv or self.alpha,))]

    def ref(self, word: str, conv: str | None = None) -> str:
        with _db(self.state / "projection.sqlite") as db:
            (found,) = db.execute(
                "SELECT span_ref FROM projection_turns WHERE conv_id = ? AND text LIKE ?",
                (conv or self.alpha, f"%{word}%")).fetchall()
        return str(found[0])

    def visible(self, word: str) -> bool:
        found = _cli(self.root, "search", word, "--project", self.project,
                     "--max-lane", "private")["results"]
        return word in json.dumps(found).lower()

    def show(self, ref: str, *extra: str) -> tuple[int, dict[str, Any]]:
        return _raw(self.root, "show", ref, *extra)

    def mcp(self, name: str, **arguments: Any) -> dict[str, Any] | None:
        paths = AppPaths(self.state, self.root / "config.toml", self.root / "cache")
        config = load_config(paths.config_file)
        ctx = open_context(bind(config, project=self.project, max_lane="private",
                                workspace=None), paths, config)
        try:
            return tools.call_tool(name, arguments, ctx)
        except tools.ToolUnavailable:
            return None
        finally:
            for conn in (ctx.board, ctx.projection):
                if conn is not None:
                    conn.close()

    def mcp_finds(self, word: str) -> bool:
        found = self.mcp("aitopsy_search_local", query=word, limit=25)
        assert found is not None
        return word in json.dumps(found).lower()

    def menu(self) -> dict[str, int]:
        listed = _cli(self.root, "search", "--list-projects", "--with-evidence",
                      "--max-lane", "private")["projects"]
        return {str(r["project_key"]): int(r["conversations"]) for r in listed}

    def claims(self, run_id: str) -> str:
        """Every pack a worker can claim for ``run_id`` now, lowercased (nothing answered)."""
        leases = []
        for _ in range(8):
            lease = _cli(self.root, "work", "claim", "--worker", "w", "--run", run_id)["lease"]
            if not lease:
                break
            leases.append(json.dumps(lease))
        return "".join(leases).lower()

    def save(self, name: str) -> Path:
        keep = self.root / f"saved-{name}"
        keep.mkdir(exist_ok=True)
        _copy(name, self.state, keep)
        return keep

    def restore(self, name: str, saved: Path) -> None:
        _copy(name, saved, self.state)


def _profile(tmp_path: Path, turns: Sequence[Turn], *, withdraw: str | None = "0-0") -> Profile:
    root = tmp_path / "origin"
    root.mkdir(parents=True)
    (root / "config.toml").write_text(PULL, encoding="utf-8")
    home, cwd = root / "home", root / "fixture-repo"
    cwd.mkdir()
    _write(home, "alpha", turns, cwd)
    _write(home, "beta", [("b0", "2026-03-19T13:04:00Z", MAR)], cwd)
    first = _cli(root, "plan-run", "--root", str(home))["plan_id"]
    with _db(root / "state" / "blackboard.sqlite") as db:
        ids = {str(n): (str(c), str(k)) for n, c, k in db.execute(
            "SELECT native_id, conv_id, project_key FROM conversations")}
    (alpha, project), (beta, _) = ids[_sid("alpha")], ids[_sid("beta")]
    profile = Profile(root, home, cwd, alpha, beta, project, first)
    if withdraw is not None:
        _cli(root, "suppress", "--evidence", f"{alpha}:{withdraw}", "--reason",
             "PROJECT_STOPPED")
    return profile


def _rule(reply: dict[str, Any]) -> str:
    return str(reply["error"]["details"].get("rule"))


def _ledger_state(p: Profile, run_id: str) -> tuple[str, int]:
    with _db(p.state / "blackboard.sqlite") as db:
        state, turns = db.execute("SELECT state, turn_count FROM chat_ledger WHERE run_id = ? "
                                  "AND conv_id = ?", (run_id, p.alpha)).fetchone()
    return str(state), int(turns)


# -- an interrupted import --------------------------------------------------------------------
def test_an_interrupted_import_keeps_both_files_on_the_previous_version(tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT])
    rows, events = p.rows(), p.events()
    sun = p.ref("sunflower")
    p.write(T_FIR, T_SUN, T_NUT, T_DRIFT)  # every recorded turn moves down
    with _db(p.state / "blackboard.sqlite", write=True) as db:
        db.execute(STOP)
    code, failed = _raw(p.root, "plan-run", "--root", str(p.home))
    with _db(p.state / "blackboard.sqlite", write=True) as db:
        db.execute("DROP TRIGGER stop_ingest")
    assert code != 0 and "plan_id" not in failed.get("data", {})
    assert p.rows() == rows and p.events() == events  # neither file moved on
    # Re-opened after the failure: every reader still sees one consistent version.
    assert not p.visible("sunflower") and p.visible("driftwood") and p.visible("mariner")
    assert not p.mcp_finds("sunflower") and p.mcp_finds("driftwood")
    code, shown = p.show(sun)
    assert code == 6 and _rule(shown) == "evidence.withdrawn"
    assert p.mcp("aitopsy_open_span", span_ref=sun) is None
    served = p.mcp("aitopsy_open_span", span_ref=p.ref("driftwood"), context_turns=0)
    assert served is not None and "driftwood" in served["text"]
    # The retry completes the import and keeps the withdrawal on the moved turn.
    plan = p.plan()
    assert _ledger_state(p, plan["plan_id"])[1] == 4
    assert [r[2] for r in p.rows()] == [FIR, SUN, NUT, DRIFT]
    assert [(i, e) for i, e, _ in p.rows()] == [(i, e) for i, e, _ in p.events()]
    assert not p.visible("sunflower") and p.visible("driftwood") and p.visible("mariner")
    code, shown = p.show(p.ref("sunflower"))
    assert code == 6 and _rule(shown) == "evidence.withdrawn"
    seen = p.claims(plan["plan_id"])
    assert "sunflower" not in seen and "driftwood" in seen and "mariner" in seen


FACTS = {"sunflower": SUN, "nutshell": NUT, "mariner": MAR, "firneedle": FIR, "driftwood": DRIFT}


def _answer(lease: dict[str, Any]) -> dict[str, Any]:
    """``map.v1`` quoting every visible planted fact verbatim (no inference)."""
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


def _drain(p: Profile, seen: list[str]) -> None:
    answer = p.root / "answer.json"
    for _ in range(12):
        lease = _cli(p.root, "work", "claim", "--worker", "w")["lease"]
        if not lease:
            return
        seen.append(json.dumps(lease).lower())
        answer.write_text(json.dumps(_answer(lease)), encoding="utf-8")
        assert _cli(p.root, "work", "submit", lease["lease_id"], str(answer))["accepted"]
    raise AssertionError("queue never drained")


def test_an_interrupted_incremental_import_resumes_without_the_withdrawn_turn(
        tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT], withdraw=None)
    _drain(p, [])
    assert _cli(p.root, "run", "--plan", p.first)["status"] == "COMPLETED"
    _cli(p.root, "suppress", "--evidence", f"{p.alpha}:0-0", "--reason", "PROJECT_STOPPED")
    rows, events = p.rows(), p.events()
    p.write(T_FIR, T_SUN, T_NUT, T_DRIFT)
    with _db(p.state / "blackboard.sqlite", write=True) as db:
        db.execute(STOP)
    code, _failed = _raw(p.root, "run", "--incremental")
    with _db(p.state / "blackboard.sqlite", write=True) as db:
        db.execute("DROP TRIGGER stop_ingest")
    assert code != 0 and p.rows() == rows and p.events() == events
    assert not p.visible("sunflower") and p.visible("driftwood") and p.visible("mariner")
    seen: list[str] = []
    runs: list[str] = []
    for _ in range(4):  # the retry resumes the reservation the interruption left
        out = _cli(p.root, "run", "--incremental")
        runs += [out["run_id"]] if out.get("run_id") else []
        if out["status"] != "AWAITING_WORKERS":
            break
        _drain(p, seen)
    assert out["status"] in ("COMPLETED", "NO_CHANGES"), out
    assert seen and "sunflower" not in "".join(seen) and "driftwood" in "".join(seen)
    assert len(p.rows()) == 4
    assert [(i, e) for i, e, _ in p.rows()] == [(i, e) for i, e, _ in p.events()]
    assert not p.visible("sunflower") and p.visible("driftwood")
    report = _cli(p.root, "verify", "--run", runs[-1], "--level", "all")
    assert report["ok"] and report["accounting"]["UNACCOUNTED"] == 0


# -- turns that move up, down or round a cycle ------------------------------------------------
def test_a_turn_moving_up_is_imported_and_earlier_citations_still_reopen(
        tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_FIR, T_SUN, T_NUT, T_DRIFT], withdraw="1-1")
    old_drift = p.ref("driftwood")  # cited by the first run at turn 3
    p.write(T_SUN, T_NUT, T_DRIFT)  # the leading turn is gone: every turn moves up
    plan = p.plan()
    assert plan["ingest"]["unparseable"] == 0
    assert _ledger_state(p, plan["plan_id"]) != ("UNPARSEABLE", 3)
    assert _ledger_state(p, plan["plan_id"])[1] == 3
    assert [r[2] for r in p.rows()] == [SUN, NUT, DRIFT]
    assert [(i, e) for i, e, _ in p.rows()] == [(i, e) for i, e, _ in p.events()]
    assert not p.visible("sunflower") and p.visible("driftwood") and p.visible("mariner")
    seen = p.claims(plan["plan_id"])
    assert "sunflower" not in seen and "driftwood" in seen and "mariner" in seen
    assert p.show(p.ref("driftwood"))[1]["data"]["text"] == DRIFT  # its new position
    code, _missing = p.show(old_drift)  # no live turn 3 any more
    assert code != 0
    frozen = p.show(old_drift, "--run", p.first, "--project", p.project)
    assert frozen[0] == 0 and frozen[1]["data"]["text"] == DRIFT  # the pinned citation


@pytest.mark.parametrize("move", ["down", "swap"])
def test_turns_moving_down_or_swapping_keep_the_withdrawal(tmp_path: Path, move: str) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT])
    if move == "down":
        p.write(T_FIR, T_SUN, T_NUT, T_DRIFT)
    else:  # the two leading turns trade places
        p.write(("a0", T_NUT[1], SUN), ("a1", T_SUN[1], NUT), T_DRIFT)
    plan = p.plan()
    assert plan["ingest"]["unparseable"] == 0
    assert [(i, e) for i, e, _ in p.rows()] == [(i, e) for i, e, _ in p.events()]
    assert not p.visible("sunflower") and p.visible("driftwood")
    assert not p.mcp_finds("sunflower")
    code, shown = p.show(p.ref("sunflower"))
    assert code == 6 and _rule(shown) == "evidence.withdrawn"
    assert "sunflower" not in p.claims(plan["plan_id"])


# -- a profile an earlier release left mismatched: projection ahead of the board --------------
def test_a_projection_ahead_of_the_board_is_withheld_until_the_retry(tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT])
    assert p.menu() == {p.project: 2}
    board = p.save("blackboard.sqlite")
    p.write(T_FIR, T_SUN, T_NUT, T_DRIFT)
    p.plan()
    p.restore("blackboard.sqlite", board)  # the earlier release committed only the projection
    assert len(p.rows()) == 4 and len(p.events()) == 3
    for word in ("sunflower", "nutshell", "driftwood", "firneedle"):  # every moved turn
        assert not p.visible(word) and not p.mcp_finds(word)
    assert p.visible("mariner") and p.mcp_finds("mariner")  # the healthy neighbour
    code, shown = p.show(p.ref("sunflower"))  # turn 1 now: no withdrawal names it
    assert code == 4 and _rule(shown) == "evidence.unverified"
    assert "sunflower" not in json.dumps(shown).lower()
    assert p.show(p.ref("driftwood"))[0] != 0
    assert p.show(p.ref("mariner", p.beta))[0] == 0
    assert p.mcp("aitopsy_open_span", span_ref=p.ref("sunflower")) is None
    assert p.mcp("aitopsy_open_span", span_ref=p.ref("mariner", p.beta)) is not None
    assert p.menu() == {p.project: 1}  # only the neighbour can be opened
    plan = p.plan()  # the retry repairs the mismatch
    assert [(i, e) for i, e, _ in p.rows()] == [(i, e) for i, e, _ in p.events()]
    assert not p.visible("sunflower") and p.visible("driftwood") and p.visible("mariner")
    assert p.show(p.ref("driftwood"))[1]["data"]["text"] == DRIFT
    assert p.mcp("aitopsy_open_span", span_ref=p.ref("sunflower")) is None
    assert p.menu() == {p.project: 2}
    assert "sunflower" not in p.claims(plan["plan_id"])


# -- a crash between the two commits: projection behind the board -----------------------------
def test_a_projection_behind_the_board_is_withheld_then_projected_again(tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT])
    old = p.save("projection.sqlite")
    old_drift = p.ref("driftwood")
    p.write(T_FIR, T_SUN, T_NUT, T_DRIFT)
    p.plan()
    p.restore("projection.sqlite", old)  # the board committed, the projection did not
    assert not p.visible("driftwood") and not p.mcp_finds("driftwood")
    assert not p.visible("sunflower") and p.visible("mariner")
    code, shown = p.show(old_drift)
    assert code == 4 and _rule(shown) == "evidence.unverified"
    plan = p.plan()  # unchanged source: the conversation is projected again, not reused
    assert [(i, e) for i, e, _ in p.rows()] == [(i, e) for i, e, _ in p.events()]
    assert p.visible("driftwood") and not p.visible("sunflower")
    assert p.show(p.ref("driftwood"))[1]["data"]["text"] == DRIFT
    seen = p.claims(plan["plan_id"])
    assert "sunflower" not in seen


def test_a_projection_behind_a_more_private_board_is_read_at_the_board_lane(
        tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT], withdraw=None)
    old = p.save("projection.sqlite")
    with (p.root / "config.toml").open("a", encoding="utf-8") as cfg:
        cfg.write('[privacy]\ndefault_lane = "private"\n')
    p.plan()  # the same text, now private on the board and in the projection
    with _db(p.state / "blackboard.sqlite") as db:
        assert db.execute("SELECT privacy_lane FROM conversations WHERE conv_id = ?",
                          (p.alpha,)).fetchone()[0] == "private"
    p.restore("projection.sqlite", old)  # crash: the projection still says local_only
    assert [(i, e) for i, e, _ in p.rows()] == [(i, e) for i, e, _ in p.events()]

    def found(lane: str) -> list[dict[str, Any]]:
        return [r for r in _cli(p.root, "search", "driftwood", "--project", p.project,
                                "--max-lane", lane)["results"] if "driftwood" in r["snippet"]]

    assert found("local_only") == []
    assert [r["privacy_lane"] for r in found("private")] == ["private"]
    ref = p.ref("driftwood")
    code, shown = p.show(ref, "--lane", "local_only")
    assert code == 6 and _rule(shown) == "lane.effective"
    assert p.show(ref)[1]["data"]["privacy_lane"] == "private"
    listed = _cli(p.root, "search", "--list-projects", "--with-evidence", "--max-lane",
                  "local_only")["projects"]
    assert all(r["project_key"] != p.project or r["conversations"] == 1 for r in listed)


def test_a_stale_row_at_the_same_revision_is_withheld_then_projected_again(
        tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT], withdraw=None)
    text = DRIFT.replace("driftwood", "seashell")
    stale = SpanRef.from_text(p.alpha, 2, 2, text, 0, len(text)).format()
    with _db(p.state / "projection.sqlite", write=True) as db:  # same event, revision, place
        db.execute("UPDATE projection_turns SET text = ?, span_ref = ? WHERE conv_id = ? "
                   "AND turn_index = 2", (text, stale, p.alpha))
    assert p.ref("seashell") == stale
    assert not p.visible("seashell") and not p.mcp_finds("seashell")
    assert p.mcp("aitopsy_open_span", span_ref=stale, context_turns=0) is None
    valid = p.mcp("aitopsy_open_span", span_ref=p.ref("nutshell"), context_turns=1)
    assert valid is not None and [t["turn"] for t in valid["turns"]] == [0, 1]
    code, shown = p.show(stale)
    assert code == 4 and _rule(shown) == "evidence.unverified"
    assert p.visible("nutshell")  # the conversation's matching turns stay available
    p.plan()  # nothing changed in the source, yet the stale row is replaced
    assert [r[2] for r in p.rows()] == [SUN, NUT, DRIFT]
    assert p.visible("driftwood") and not p.visible("seashell")
    assert p.mcp("aitopsy_open_span", span_ref=p.ref("driftwood"), context_turns=0)


@pytest.mark.parametrize("stored", ["", "6a12", "X" * 64], ids=["blank", "short", "nonhex"])
def test_an_unreadable_digest_withholds_a_rewritten_turn_from_every_reader(
        tmp_path: Path, stored: str) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT])  # the first turn is withdrawn
    cited = p.ref("nutshell")  # as the first run froze it
    text = NUT.replace("nutshell", "seashell")
    stale = SpanRef.from_text(p.alpha, 1, 1, text, 0, len(text)).format()
    with _db(p.state / "blackboard.sqlite", write=True) as db:  # a restore damaged the digest
        db.execute("UPDATE events SET text_hash = ? WHERE conv_id = ? AND turn_index = 1",
                   (stored, p.alpha))
    with _db(p.state / "projection.sqlite", write=True) as db:  # same event, revision, place
        db.execute("UPDATE projection_turns SET text = ?, span_ref = ? WHERE conv_id = ? "
                   "AND turn_index = 1", (text, stale, p.alpha))
    assert not p.visible("seashell") and not p.mcp_finds("seashell")
    code, shown = p.show(stale)
    assert code == 4 and _rule(shown) == "evidence.unverified"
    assert "seashell" not in json.dumps(shown).lower()
    assert p.mcp("aitopsy_open_span", span_ref=stale, context_turns=0) is None
    seen = p.claims(p.first)
    assert "seashell" not in seen and "sunflower" not in seen and "mariner" in seen
    # The conversation's provable turn and its neighbour stay available.
    assert p.visible("driftwood") and p.mcp_finds("driftwood") and p.visible("mariner")
    assert p.show(p.ref("driftwood"))[1]["data"]["text"] == DRIFT
    assert p.mcp("aitopsy_open_span", span_ref=p.ref("driftwood"), context_turns=0)
    assert p.menu() == {p.project: 2}
    frozen = p.show(cited, "--run", p.first, "--project", p.project)  # the run's own pin
    assert frozen[0] == 0 and frozen[1]["data"]["text"] == NUT
    p.plan()  # nothing changed in the source, yet the turn is recorded and projected again
    assert [r[2] for r in p.rows()] == [SUN, NUT, DRIFT]
    assert p.events()[1][2] == text_digest(NUT)
    assert p.visible("nutshell") and not p.visible("seashell") and not p.visible("sunflower")
    assert p.show(p.ref("nutshell"))[1]["data"]["text"] == NUT


# -- a reader that straddles a concurrent import -----------------------------------------------
@pytest.mark.parametrize("reader", ["cli", "mcp"])
def test_a_search_straddling_an_import_never_pairs_new_turns_with_old_withdrawals(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, reader: str) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT, T_DRIFT])
    p.write(T_FIR, T_SUN, T_NUT, T_DRIFT)
    real = msearch.EvidenceGuard
    imported: list[str] = []

    class Racing(real):  # type: ignore[misc,valid-type]
        @classmethod
        def load(cls, board: Any, config: Any, project_key: str) -> Any:
            guard = real.load(board, config, project_key)  # this request's withdrawals
            if not imported:  # an import commits both files while the request runs
                imported.append(p.plan()["plan_id"])
            return guard

    monkeypatch.setattr(msearch, "EvidenceGuard", Racing)
    found = p.visible("sunflower") if reader == "cli" else p.mcp_finds("sunflower")
    assert imported and len(p.events()) == 4  # the import really ran in between
    assert not found
    monkeypatch.setattr(msearch, "EvidenceGuard", real)
    assert not p.visible("sunflower") and p.visible("driftwood") and p.visible("mariner")


# -- healthy controls ---------------------------------------------------------------------------
def test_repeated_scans_and_appends_keep_rows_and_visibility(tmp_path: Path) -> None:
    p = _profile(tmp_path, [T_SUN, T_NUT], withdraw=None)

    def rowids() -> dict[str, int]:
        with _db(p.state / "projection.sqlite") as db:
            return {str(e): int(r) for r, e in db.execute(
                "SELECT rowid, event_id FROM projection_turns WHERE conv_id = ?", (p.alpha,))}

    kept = rowids()
    p.plan()  # the same transcript again
    assert rowids() == kept
    assert p.visible("sunflower") and p.visible("nutshell")
    assert p.show(p.ref("nutshell"))[1]["data"]["text"] == NUT
    p.write(T_SUN, T_NUT, T_DRIFT)  # an append
    p.plan()
    now = rowids()
    assert {k: now[k] for k in kept} == kept and len(now) == 3
    assert p.visible("sunflower") and p.visible("driftwood")
    assert p.show(p.ref("sunflower"))[1]["data"]["text"] == SUN
    assert p.show(p.ref("driftwood"))[1]["data"]["text"] == DRIFT
    served = p.mcp("aitopsy_open_span", span_ref=p.ref("nutshell"), context_turns=1)
    assert served is not None and [t["turn"] for t in served["turns"]] == [0, 1, 2]
    assert p.menu() == {p.project: 2}
