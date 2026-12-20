"""A withdrawal that reached an unchanged copy outlives a change to the branch holding the link.

Synthetic Claude Code sessions only, in disposable profiles with an explicit ``--root``,
``--state-dir`` and ``--config``. Two sessions of one project open with the same two
messages and keep their own endings. Imported by one plan (message ids that are not UUIDs),
normalization records which one copies the other; imported by separate plans (UUID message
ids), :mod:`aitopsy.pipeline.native_copies` does. Either way one branch holds the link, and
a withdrawal on either side reaches the shared messages of the other.

When only the link holder changes -- an appended, prepended or edited message -- what it
carried to the unchanged branch stays withdrawn there: live ``show``, ``show --run`` on the
earlier run, worker claims and search. A plain append keeps the link itself, so a later
withdrawal on either side still reaches the shared turns. Also covered: whole and range
withdrawals, withdrawn citations of a note or a decision, duplicates, three branches in a
chain (from the holder and from the owner), an append after a change that ended the link, a
later change after a kept link, look-alike sessions that are never held, held copies whose
link was already unproven, rollback, the withdrawal's own reason and time, and the cost of
a refresh for unrelated projects.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from aitopsy.board import withdrawal_copies as copied
from aitopsy.board.connection import immediate, utc_now_iso
from aitopsy.board.migrate import open_board
from aitopsy.board.suppressions import record_evidence
from aitopsy.cli import run as cli_run
from aitopsy.pipeline import parse_data_block
from aitopsy.pipeline import withdrawal_refresh as wr

ASK = "Keep the heron payroll ledger in src/heron.py for nine weeks after each quarter closes."
REPLY = "The basalt freight table in data/basalt.csv lists every courier by loading bay."
ENDS = {
    "a": "Branch a files the amber tally in reports/amber.csv before the Thursday review.",
    "b": "Branch b files the cobalt tally in reports/cobalt.csv before the Thursday review.",
    "c": "Branch c files the juniper tally in reports/juniper.csv before the Thursday review.",
}
WORDS = {"a": "amber tally", "b": "cobalt tally", "c": "juniper tally"}
CLOSE = "The cobalt figures also list the depot totals for the regional office."
PRE = "Pin the walnut release tag in docs/walnut.md before the audit starts."
POST = "Attach the maple checksum list in docs/maple.md after the audit ends."
PEER = "refresh-withdrawals:peer"
KEPT = "withdrawal_kept_on_copy"
CONFIG = ('[inference]\nmode="work_pull"\nworker_lane="private"\n'
          '[sink]\nkind="sqlite"\ndestination={sink}\n[sink.options]\naccept_private=true\n')
SESSION = {"a": 1, "b": 2, "c": 3, "z": 9}
Turn = tuple[str, str, str, str]  # (message id, role, text, timestamp)


def sid(name: str) -> str:
    return f"{SESSION[name]:08x}-7a3c-4d1e-9b2f-6c5d4e3f2a1b"


def mid(n: int, uuids: bool) -> str:
    return f"5c1e9a7d-2b4f-4e8a-9d3c-{n:012x}" if uuids else f"m{n}"


def at(minute: int, second: int = 0, *, day: int = 2) -> str:
    return f"2026-04-{day:02d}T08:{minute:02d}:{second:02d}Z"


def branch(name: str, uuids: bool, *, day: int = 2) -> list[Turn]:
    """``a``, ``b`` and ``c`` share their first two messages; each keeps its own ending."""
    opening = [(mid(1, uuids), "user", ASK, at(0, day=day)),
               (mid(2, uuids), "assistant", REPLY, at(0, 5, day=day))]
    tail = {"a": [(mid(3, uuids), "user", ENDS["a"], at(1, day=day))],
            "b": [(mid(4, uuids), "user", ENDS["b"], at(2, day=day)),
                  (mid(5, uuids), "assistant", CLOSE, at(2, 5, day=day))],
            "c": [(mid(6, uuids), "user", ENDS["c"], at(3, day=day))]}[name]
    return [*opening, *tail]


class Profile:
    def __init__(self, root: Path) -> None:
        self.root, self.state, self.config = root, root / "state", root / "config.toml"
        root.mkdir(parents=True)
        self.config.write_text(CONFIG.format(sink=json.dumps(str(root / "knowledge.sqlite"))),
                               encoding="utf-8")
        self.folders: dict[str, Path] = {}
        self.turns: dict[str, list[Turn]] = {}
        self.first: dict[str, str] = {}  # branch -> the plan that imported it first
        self.runs: list[str] = []

    def cli(self, *args: str, ok: bool = True) -> dict[str, Any]:
        out = io.StringIO()
        argv = ["--json", "--state-dir", str(self.state), "--config", str(self.config), *args]
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli_run(argv, out=out)
        reply = json.loads(out.getvalue())
        if ok:
            assert code == 0, (args[0], reply)
            return dict(reply["data"])
        return dict(reply.get("data") or {}) if code == 0 else {"refused": code}

    def rows(self, sql: str, *params: Any, db: str = "blackboard") -> list[tuple[Any, ...]]:
        uri = (self.state / f"{db}.sqlite").as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
            return [tuple(r) for r in conn.execute(sql, params)]

    def write(self, name: str, turns: Sequence[Turn], *, folder: Path | None = None,
              cwd: str = "repo") -> None:
        folder = folder or self.folders.get(name) or self.root / f"src-{name}"
        self.folders[name] = folder
        path = folder / ".claude" / "projects" / "demo" / f"{sid(name)}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        (self.root / cwd).mkdir(exist_ok=True)
        path.write_text("".join(json.dumps({
            "type": role, "uuid": uid, "sessionId": sid(name), "cwd": str(self.root / cwd),
            "timestamp": stamp, "message": {"role": role, "content": text}}) + "\n"
            for uid, role, text, stamp in turns), encoding="utf-8")
        self.turns[name] = list(turns)

    def change(self, name: str, how: str) -> None:
        turns = list(self.turns[name])
        uuids = "-" in turns[0][0]
        if how == "append":
            turns.append((mid(90, uuids), "user", POST, "2026-04-02T09:00:00Z"))
        elif how == "prepend":
            turns.insert(0, (mid(91, uuids), "user", PRE, "2026-04-02T07:00:00Z"))
        else:  # the shared message itself, edited on this branch only
            uid, role, text, stamp = turns[0]
            turns[0] = (uid, role, text.replace("nine", "twelve"), stamp)
        self.write(name, turns)

    def plan(self, name: str) -> dict[str, Any]:
        data = self.cli("plan-run", "--root", str(self.folders[name]))
        self.runs.append(str(data["plan_id"]))
        for other, folder in self.folders.items():
            if folder == self.folders[name]:
                self.first.setdefault(other, str(data["plan_id"]))
        return data

    def conv(self, name: str) -> str:
        (cid,) = [r[0] for r in self.rows("SELECT conv_id FROM conversations WHERE native_id = ?",
                                          sid(name))]
        return str(cid)

    def meta(self, cid: str) -> dict[str, Any]:
        return dict(json.loads(self.rows("SELECT metadata_json FROM conversations "
                                         "WHERE conv_id = ?", cid)[0][0]))

    def key(self, cid: str) -> str:
        return str(self.rows("SELECT project_key FROM conversations WHERE conv_id = ?", cid)[0][0])

    def blocks(self, cid: str) -> set[tuple[Any, ...]]:
        return set(self.rows("SELECT turn_start, turn_end, cohort, reason, suppressed_at FROM "
                             "evidence_suppressions WHERE conv_id = ?", cid))

    def every_block(self) -> list[tuple[Any, ...]]:
        return self.rows("SELECT conv_id, turn_start, turn_end, cohort, reason, suppressed_at "
                         "FROM evidence_suppressions ORDER BY rowid")

    def spans(self) -> dict[tuple[str, int], str]:
        return {(str(c), int(i)): str(r) for c, i, r in self.rows(
            "SELECT conv_id, turn_index, span_ref FROM projection_turns", db="projection")}

    def opens(self, span: str, run_id: str | None = None, key: str | None = None) -> bool:
        extra = ["--run", run_id, "--project", str(key)] if run_id else []
        return bool(self.cli("show", span, *extra, ok=False).get("verified"))

    def found(self, query: str, key: str) -> str:
        return json.dumps(self.cli("search", query, "--project", key, "--max-lane", "private"))

    def offered(self) -> set[tuple[str, int]]:
        """Every turn the work of every recorded run offers now (claims only, once each)."""
        seen: set[tuple[str, int]] = set()
        for run_id in dict.fromkeys(self.runs):
            for _ in range(20):
                lease = self.cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
                if not lease:
                    break
                for unit in parse_data_block(lease["messages"][-1]["content"])["units"]:
                    seen |= {(str(unit["conv_id"]), int(r["turn"])) for r in unit["turns"]}
            else:
                raise AssertionError("work never drained")
        return seen


def _issues(plan: dict[str, Any], code: str) -> list[dict[str, Any]]:
    return [i for i in plan["ingest"]["issues"] if i.get("code") == code]


def _pair(p: Profile, plans: str) -> tuple[str, str]:
    """Import ``a`` and ``b`` (one plan, or one each); return (link holder, other branch)."""
    if plans == "one":
        shared = p.root / "src-ab"
        p.write("a", branch("a", False), folder=shared)
        p.write("b", branch("b", False), folder=shared)
        p.plan("a")
    else:
        for name in "ab":
            p.write(name, branch(name, True))
            p.plan(name)
    holders = [n for n in "ab" if p.meta(p.conv(n)).get("lineage")]
    assert len(holders) == 1, holders
    return holders[0], "b" if holders[0] == "a" else "a"


def _withdraw(p: Profile, cid: str, scope: str, reason: str = "BIO_CORRECTION") -> str:
    """Withdraw ``scope`` (``whole`` or an ``a-b`` range) of ``cid``; its suppressed_at."""
    span = ["--conv-ids", cid] if scope == "whole" else ["--evidence", f"{cid}:{scope}"]
    p.cli("suppress", *span, "--reason", reason)
    start, end = (-1, -1) if scope == "whole" else map(int, scope.split("-"))
    return str(p.rows("SELECT suppressed_at FROM evidence_suppressions WHERE conv_id = ? "
                      "AND turn_start = ? AND turn_end = ?", cid, start, end)[0][0])


# -- the unchanged branch keeps what the holder's withdrawal carried --------------------------
@pytest.mark.parametrize("scope", ["0-0", "whole"])
@pytest.mark.parametrize("change", ["append", "prepend", "edit"])
@pytest.mark.parametrize("plans", ["one", "two"])
def test_the_unchanged_branch_keeps_the_holders_withdrawal(
        tmp_path: Path, plans: str, change: str, scope: str) -> None:
    p = Profile(tmp_path / "p")
    holder, peer = _pair(p, plans)
    h, q = p.conv(holder), p.conv(peer)
    link = p.meta(h)["lineage"]
    stamp = _withdraw(p, h, scope)
    p.change(holder, change)
    plan = p.plan(holder)
    spans, key, run = p.spans(), p.key(q), p.first[peer]
    held = {0, 1} if scope == "whole" else {0}
    turns = set(range(len(p.turns[peer])))
    for turn in turns:  # live, the earlier run's frozen version, and the earlier run's work
        assert p.opens(spans[q, turn]) is (turn not in held), turn
        assert p.opens(spans[q, turn], run, key) is (turn not in held), turn
    offered = p.offered()
    assert {t for c, t in offered if c == q} == turns - held
    assert q not in p.found("heron payroll", key) and q in p.found(WORDS[peer], key)
    if change == "append":  # the copied prefix is unchanged: the link stands, nothing is added
        assert p.meta(h)["lineage"] == link
        assert p.blocks(q) == set() and _issues(plan, KEPT) == []
        if scope != "whole":  # the new message itself stays available on the holder
            assert (h, len(p.turns[holder]) - 1) in offered
    else:
        span = (0, 1) if scope == "whole" else (0, 0)
        assert "lineage" not in p.meta(h)
        assert p.blocks(q) == {(*span, PEER, "BIO_CORRECTION", stamp)}  # its reason and time
        assert [(i["conv_id"], i["blocks"]) for i in _issues(plan, KEPT)] == [(q, 1)]
        assert "heron" not in json.dumps(_issues(plan, KEPT))  # ids and counts only
    assert p.plan(holder)["ingest"]["issues"] == []  # recorded once; a rescan changes nothing


# -- the other direction: a withdrawal on the unchanged branch, the holder changes -------------
@pytest.mark.parametrize("plans", ["one", "two"])
def test_the_changed_holder_records_the_copy_where_it_moved(tmp_path: Path, plans: str) -> None:
    p = Profile(tmp_path / "p")
    holder, peer = _pair(p, plans)
    h, q = p.conv(holder), p.conv(peer)
    _withdraw(p, q, "0-0")
    p.change(holder, "prepend")
    plan = p.plan(holder)
    assert {r[:4] for r in p.blocks(h)} == {(1, 1, wr.COPY_COHORT, "BIO_CORRECTION")}
    assert {r[:4] for r in p.blocks(q)} == {(0, 0, "", "BIO_CORRECTION")}  # untouched
    assert _issues(plan, KEPT) == []  # the refreshed branch is never anyone's kept copy
    spans = p.spans()
    assert not p.opens(spans[h, 1]) and p.opens(spans[h, 0]) and p.opens(spans[h, 3])


# -- a plain append keeps the link for withdrawals made later ---------------------------------
@pytest.mark.parametrize("side", ["holder", "other"])
@pytest.mark.parametrize("plans", ["one", "two"])
def test_an_append_keeps_the_link_for_a_later_withdrawal(tmp_path: Path, plans: str,
                                                         side: str) -> None:
    p = Profile(tmp_path / "p")
    holder, peer = _pair(p, plans)
    h, q = p.conv(holder), p.conv(peer)
    link = p.meta(h)["lineage"]
    p.change(holder, "append")
    p.plan(holder)
    assert p.meta(h)["lineage"] == link
    target, other = (h, q) if side == "holder" else (q, h)
    _withdraw(p, target, "1-1", "NOISE_COHORT")
    spans = p.spans()
    assert not p.opens(spans[other, 1])  # the shared reply, withdrawn on the other side
    assert p.opens(spans[other, 0]) and p.opens(spans[other, 2])  # the rest stays
    assert p.blocks(other) == set()  # carried when read; nothing is recorded for it


# -- an append after a change that ended the link -------------------------------------------
def test_an_append_after_a_linkless_change_records_nothing_more(tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    holder, peer = _pair(p, "one")
    h, q = p.conv(holder), p.conv(peer)
    _withdraw(p, h, "0-0")
    p.change(holder, "prepend")
    p.plan(holder)
    before = p.every_block()
    assert (q, 0, 0, PEER, "BIO_CORRECTION") in [r[:5] for r in before]
    p.change(holder, "append")
    plan = p.plan(holder)
    assert p.every_block() == before and _issues(plan, KEPT) == []
    assert "lineage" not in p.meta(h)  # an ended link is never recorded again
    spans = p.spans()
    assert not p.opens(spans[q, 0]) and p.opens(spans[q, 1]) and p.opens(spans[q, 2])
    assert p.opens(spans[h, len(p.turns[holder]) - 1])  # the appended message


# -- a withdrawal made after a kept link, then another change ---------------------------------
@pytest.mark.parametrize("plans", ["one", "two"])
def test_a_withdrawal_after_an_append_survives_a_later_change(tmp_path: Path,
                                                              plans: str) -> None:
    p = Profile(tmp_path / "p")
    holder, peer = _pair(p, plans)
    h, q = p.conv(holder), p.conv(peer)
    p.change(holder, "append")
    p.plan(holder)
    stamp = _withdraw(p, h, "1-1", "OPERATOR_RETRACT")
    p.change(holder, "prepend")
    plan = p.plan(holder)
    assert p.blocks(q) == {(1, 1, PEER, "OPERATOR_RETRACT", stamp)}
    assert [i["conv_id"] for i in _issues(plan, KEPT)] == [q]
    spans, key, run = p.spans(), p.key(q), p.first[peer]
    assert not p.opens(spans[q, 1]) and not p.opens(spans[q, 1], run, key)
    assert p.opens(spans[q, 0]) and p.opens(spans[q, 2])
    assert {t for c, t in p.offered() if c == q} == set(range(len(p.turns[peer]))) - {1}


# -- three branches: a chain from the holder, and from the owner -----------------------------
@pytest.mark.parametrize("changed", ["c", "a"])
def test_every_branch_of_a_chain_keeps_the_withdrawal(tmp_path: Path, changed: str) -> None:
    p = Profile(tmp_path / "p")
    for name in "abc":  # imported one at a time: b and c record links, a records none
        p.write(name, branch(name, True))
        p.plan(name)
    assert not p.meta(p.conv("a")).get("lineage")
    assert all(p.meta(p.conv(n)).get("lineage") for n in "bc")
    stamp = _withdraw(p, p.conv(changed), "0-0")
    p.change(changed, "prepend")
    plan = p.plan(changed)
    others = [n for n in "abc" if n != changed]
    assert sorted(i["conv_id"] for i in _issues(plan, KEPT)) == sorted(p.conv(n) for n in others)
    spans = p.spans()
    for name in others:
        cid = p.conv(name)
        assert (0, 0, PEER, "BIO_CORRECTION", stamp) in p.blocks(cid)
        run, key = p.first[name], p.key(cid)
        assert not p.opens(spans[cid, 0]) and not p.opens(spans[cid, 0], run, key)
        assert p.opens(spans[cid, 2]) and p.opens(spans[cid, 2], run, key)  # its own ending
    offered = p.offered()
    for name in others:
        assert (p.conv(name), 0) not in offered and (p.conv(name), 2) in offered


# -- withdrawn citations of a note or a decision ----------------------------------------------
def _cite(p: Profile, kind: str, ref: str, project: str) -> str:
    """Suppress a synthetic note or decision that cites ``ref`` alone; its suppressed_at."""
    now = utc_now_iso()
    body = hashlib.sha256(kind.encode()).hexdigest()
    conn = open_board(p.state / "blackboard.sqlite")
    try:
        with immediate(conn):
            if kind == "decision":
                conn.execute("INSERT INTO decision_records (decision_id, project_key, statement, "
                             "span_refs_json, created_at) VALUES ('d-heron', ?, ?, ?, ?)",
                             (project, ASK, json.dumps([ref]), now))
                conn.execute("INSERT INTO artifact_suppressions (project_key, target_kind, "
                             "target_id, reason, prior_status, suppressed_at) VALUES "
                             "(?, 'decision', 'd-heron', 'NOISE_COHORT', 'ACTIVE', ?)",
                             (project, now))
            else:
                conn.execute("INSERT INTO objects (hash, kind, size_bytes, body, created_at) "
                             "VALUES (?, 'text', 0, x'', ?)", (body, now))
                conn.execute("INSERT INTO artifacts (artifact_id, kind, title, body_hash, "
                             "privacy_lane, status, created_at, updated_at) VALUES ('ar_kd_heron', "
                             "'knowledge_doc', 't', ?, 'local_only', 'RETRACTED', ?, ?)",
                             (body, now, now))
                conn.execute("INSERT INTO artifact_evidence (artifact_id, span_ref, verified) "
                             "VALUES ('ar_kd_heron', ?, 1)", (ref,))
                conn.execute("INSERT INTO artifact_suppressions (project_key, target_kind, "
                             "target_id, reason, prior_status, artifact_version, body_hash, "
                             "evidence_hash, suppressed_at) VALUES (?, 'artifact', 'ar_kd_heron', "
                             "'NOISE_COHORT', 'VERIFIED', 1, ?, ?, ?)", (project, body, body, now))
    finally:
        conn.close()
    return now


@pytest.mark.parametrize("kind", ["artifact", "decision"])
def test_a_withdrawn_citation_on_the_holder_stays_on_the_copy(tmp_path: Path,
                                                              kind: str) -> None:
    p = Profile(tmp_path / "p")
    holder, peer = _pair(p, "one")
    h, q = p.conv(holder), p.conv(peer)
    spans = p.spans()
    stamp = _cite(p, kind, spans[h, 0], p.key(h))
    assert not p.opens(spans[q, 0]) and p.blocks(q) == set()  # carried when read
    p.change(holder, "prepend")
    plan = p.plan(holder)
    assert p.blocks(q) == {(0, 0, PEER, "NOISE_COHORT", stamp)}  # a turn range from now on
    assert [i["conv_id"] for i in _issues(plan, KEPT)] == [q]
    spans, key, run = p.spans(), p.key(q), p.first[peer]
    assert not p.opens(spans[q, 0]) and not p.opens(spans[q, 0], run, key)
    assert p.opens(spans[q, 1]) and p.opens(spans[q, 2], run, key)
    assert {t for c, t in p.offered() if c == q} == set(range(len(p.turns[peer]))) - {0}


# -- duplicates: an exact copy whose own file changes ---------------------------------------
@pytest.mark.parametrize("change", ["append", "prepend"])
def test_a_changed_duplicate_keeps_its_withdrawal_on_the_original(tmp_path: Path,
                                                                  change: str) -> None:
    p = Profile(tmp_path / "p")
    shared = p.root / "src-ab"
    p.write("a", branch("a", False), folder=shared)
    p.write("b", [(u, r, t, s) for u, r, t, s in branch("a", False)], folder=shared)
    p.plan("a")
    dups = [n for n in "ab" if p.meta(p.conv(n)).get("duplicate")]
    assert len(dups) == 1, dups
    dup, keeper = dups[0], "b" if dups[0] == "a" else "a"
    d, k = p.conv(dup), p.conv(keeper)
    stamp = _withdraw(p, d, "0-0")
    assert not p.opens(p.spans()[k, 0])
    p.change(dup, change)
    plan = p.plan(dup)
    spans = p.spans()
    assert not p.opens(spans[k, 0]) and p.opens(spans[k, 1]) and p.opens(spans[k, 2])
    if change == "append":  # the copied turns stand: the copy keeps its recorded relation
        assert p.blocks(k) == set() and _issues(plan, KEPT) == []
        assert p.meta(d)["lineage"]["of"] == k and p.meta(d)["lineage"]["shared_turns"] == 3
        _withdraw(p, k, "1-1", "NOISE_COHORT")  # a later withdrawal on the original
        assert not p.opens(p.spans()[d, 1]) and p.opens(p.spans()[d, 2])
    else:
        assert p.blocks(k) == {(0, 0, PEER, "BIO_CORRECTION", stamp)}
        assert [i["conv_id"] for i in _issues(plan, KEPT)] == [k]


# -- look-alike sessions never receive a block ----------------------------------------------
@pytest.mark.parametrize("mode", ["other ids", "later", "elsewhere", "roles", "changed text"])
def test_lookalike_sessions_stay_available(tmp_path: Path, mode: str) -> None:
    p = Profile(tmp_path / "p")
    holder, _peer = _pair(p, "two")
    turns = branch("a", True)
    cwd = "repo"
    if mode == "other ids":
        turns = [(mid(100 + i, True), r, t, s) for i, (_u, r, t, s) in enumerate(turns)]
    elif mode == "later":
        turns = branch("a", True, day=3)
    elif mode == "elsewhere":
        cwd = "elsewhere"
    elif mode == "roles":
        turns = [(u, "assistant" if r == "user" else "user", t, s) for u, r, t, s in turns]
    else:
        turns[0] = (turns[0][0], "user", ASK.replace("heron", "plover"), turns[0][3])
    p.write("z", turns, cwd=cwd)
    p.plan("z")
    z = p.conv("z")
    _withdraw(p, p.conv(holder), "whole")
    p.change(holder, "prepend")
    plan = p.plan(holder)
    assert z not in json.dumps(plan["ingest"]["issues"]) and p.blocks(z) == set()
    assert not p.meta(z).get("lineage")
    spans = p.spans()
    assert all(p.opens(spans[z, t]) for t in range(3))
    assert {t for c, t in p.offered() if c == z} == {0, 1, 2}


# -- rollback: a failed refresh keeps neither the copy's block nor anything else -------------
def test_a_failed_refresh_rolls_back_the_copy_block(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    p = Profile(tmp_path / "p")
    holder, peer = _pair(p, "one")
    h, q = p.conv(holder), p.conv(peer)
    _withdraw(p, h, "0-0")
    blocks, meta = p.every_block(), p.meta(h)
    events = p.rows("SELECT turn_index, text_hash FROM events WHERE conv_id = ? ORDER BY 1", h)
    texts = p.rows("SELECT turn_index, text FROM projection_turns WHERE conv_id = ? ORDER BY 1",
                   h, db="projection")
    p.change(holder, "prepend")
    real = wr.RefreshGuard.finish

    def finish_then_fail(self: wr.RefreshGuard, result: Any = None) -> Any:
        assert real(self, result)  # the copy's block was written in this transaction
        raise sqlite3.OperationalError("disk I/O error (synthetic)")

    monkeypatch.setattr(wr.RefreshGuard, "finish", finish_then_fail)
    assert p.cli("plan-run", "--root", str(p.folders[holder]), ok=False) == {"refused": 1}
    assert p.every_block() == blocks and p.meta(h) == meta
    assert p.rows("SELECT turn_index, text_hash FROM events WHERE conv_id = ? ORDER BY 1",
                  h) == events
    assert p.rows("SELECT turn_index, text FROM projection_turns WHERE conv_id = ? ORDER BY 1",
                  h, db="projection") == texts
    assert not p.opens(p.spans()[q, 0])  # still carried from the unchanged board
    monkeypatch.setattr(wr.RefreshGuard, "finish", real)
    p.plan(holder)
    assert {r[:4] for r in p.blocks(q)} == {(0, 0, PEER, "BIO_CORRECTION")}


# -- the guard itself, on a board written by hand ---------------------------------------------
def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class Board:
    """Conversations of a hand-written board; a refresh rewrites one as persist_batch does."""

    def __init__(self, tmp_path: Path) -> None:
        self.conn = open_board(tmp_path / "state" / "blackboard.sqlite")
        with immediate(self.conn):
            self.conn.execute("INSERT INTO source_stores (store_id, adapter_id, root_path, kind, "
                              "status, discovered_at) VALUES ('s', 'claude_code', 'fixture', "
                              "'jsonl_dir', 'READY', 'now')")

    def add(self, conv: str, texts: Sequence[str], *, project: str = "p",
            link: dict[str, Any] | None = None, stamps: Sequence[str] | None = None) -> None:
        meta = {"lineage": link} if link else {}
        with immediate(self.conn):
            self.conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, "
                              "project_key, turn_count, metadata_json) VALUES (?, 's', ?, ?, ?, ?)",
                              (conv, conv, project, len(texts), json.dumps(meta)))
            self._events(conv, texts, stamps)
            if link:
                self.conn.execute("INSERT INTO edges (src_id, dst_id, kind, created_at) "
                                  "VALUES (?, ?, 'fork', 'now')", (conv, link["of"]))

    def _events(self, conv: str, texts: Sequence[str], stamps: Sequence[str] | None) -> None:
        for i, text in enumerate(texts):
            ts = stamps[i] if stamps else f"2026-04-02T08:00:{i:02d}Z"
            self.conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, ts, "
                              "text_hash) VALUES (?, ?, ?, 'human_typed', ?, ?)",
                              (f"{conv}-{i}-{_digest(text)[:8]}", conv, i, ts, _digest(text)))

    def withdraw(self, conv: str, start: int, end: int, reason: str = "PROJECT_STOPPED") -> str:
        with immediate(self.conn):
            record_evidence(self.conn, conv, start, end, reason=reason)
        return str(self.conn.execute("SELECT suppressed_at FROM evidence_suppressions WHERE "
                                     "conv_id = ? AND turn_start = ?", (conv, start)).fetchone()[0])

    def rewrite(self, guard: wr.RefreshGuard, conv: str, texts: Sequence[str], *,
                link: dict[str, Any] | None = None) -> Any:
        """Replace ``conv``'s events and metadata (no link unless ``link``) as persist_batch
        does, inside the caller's transaction; returns what ``guard.relink`` recorded."""
        held = guard.capture(conv)
        self.conn.execute("DELETE FROM events WHERE conv_id = ?", (conv,))
        meta = {"lineage": link} if link else {}
        self.conn.execute("UPDATE conversations SET turn_count = ?, metadata_json = ? "
                          "WHERE conv_id = ?", (len(texts), json.dumps(meta), conv))
        self._events(conv, texts, None)
        guard.apply(held)
        return guard.relink(conv)

    def refresh(self, conv: str, texts: Sequence[str], *, also: Sequence[str] = (),
                link: dict[str, Any] | None = None,
                ) -> tuple[wr.RefreshGuard, dict[str, tuple[tuple[int, int], ...]], Any]:
        """One batch that re-imports ``conv`` (and lists ``also`` as read again, unchanged)."""
        with immediate(self.conn):
            guard = wr.RefreshGuard(self.conn, [conv, *also])
            relinked = self.rewrite(guard, conv, texts, link=link)
            added = guard.finish()
        return guard, added, relinked

    def rows(self, conv: str) -> set[tuple[Any, ...]]:
        return {tuple(r) for r in self.conn.execute(
            "SELECT turn_start, turn_end, cohort, reason FROM evidence_suppressions "
            "WHERE conv_id = ?", (conv,))}

    def lineage(self, conv: str) -> Any:
        return json.loads(self.conn.execute("SELECT metadata_json FROM conversations WHERE "
                                            "conv_id = ?", (conv,)).fetchone()[0]).get("lineage")


S, N, X, Y, E = "shared", "next", "x-end", "y-end", "extra"
LINK = {"of": "x", "shared_turns": 2, "reason": "shared prefix"}


@pytest.fixture()
def hand(tmp_path: Path) -> Any:
    board = Board(tmp_path)
    yield board
    board.conn.close()


def test_a_block_still_carried_adds_nothing_and_a_lost_one_is_recorded(hand: Board) -> None:
    hand.add("x", [S, N, X])
    hand.add("y", [S, N, Y], link=LINK)
    stamp = hand.withdraw("y", 0, 0)
    _guard, added, relinked = hand.refresh("y", [S, N, Y, E])  # an append: the link stands
    assert relinked == LINK and hand.lineage("y") == LINK
    assert added == {} and hand.rows("x") == set()
    _guard, added, relinked = hand.refresh("y", [E, S, N, Y, E])  # a prepend ends it
    assert relinked is None and hand.lineage("y") is None and added == {"x": ((0, 0),)}
    assert hand.rows("x") == {(0, 0, PEER, "PROJECT_STOPPED")}
    assert hand.conn.execute("SELECT suppressed_at FROM evidence_suppressions "
                             "WHERE conv_id = 'x'").fetchone()[0] == stamp  # the original time


def test_a_turn_two_changed_branches_carried_keeps_the_first_time_and_reason(
        hand: Board) -> None:
    hand.add("x", [S, N, X])
    hand.add("y", [S, N, Y], link=LINK)
    hand.add("z", [S, N, "z-end"], link=LINK)
    first = hand.withdraw("y", 0, 0, "PROJECT_STOPPED")
    later = hand.withdraw("z", 0, 0, "BIO_CORRECTION")
    assert first < later
    with immediate(hand.conn):  # one batch prepends a message to both branches
        guard = wr.RefreshGuard(hand.conn, ["y", "z"])
        hand.rewrite(guard, "y", [E, S, N, Y])
        hand.rewrite(guard, "z", [E, S, N, "z-end"])
        added = guard.finish()
    assert added == {"x": ((0, 0),)}
    assert [tuple(r) for r in hand.conn.execute(
        "SELECT turn_start, turn_end, cohort, reason, suppressed_at FROM evidence_suppressions "
        "WHERE conv_id = 'x'")] == [(0, 0, PEER, "BIO_CORRECTION", first)]  # since the first


def test_each_lost_block_keeps_its_own_turns_reason_and_time(hand: Board) -> None:
    hand.add("x", [S, N, X])
    hand.add("y", [S, N, Y], link=LINK)
    first = hand.withdraw("y", 1, 1, "PROJECT_STOPPED")
    whole = hand.withdraw("y", -1, -1, "TIER0_COMPLIANCE")  # later: the whole of y
    _g, added, _r = hand.refresh("y", [E, S, N, Y])
    assert added == {"x": ((0, 1), (1, 1))}
    assert {tuple(r) for r in hand.conn.execute(
        "SELECT turn_start, turn_end, reason, suppressed_at FROM evidence_suppressions "
        "WHERE conv_id = 'x'")} == {(0, 1, "TIER0_COMPLIANCE", whole),  # the copied part
                                    (1, 1, "PROJECT_STOPPED", first)}  # withheld since then


def test_a_link_is_kept_only_for_unchanged_copied_turns_in_one_compartment(hand: Board) -> None:
    hand.add("x", [S, N, X])
    hand.add("y", [S, N, Y], link=LINK)
    hand.add("w", [S, N, Y], project="q", link=LINK)  # names x across compartments
    _g, _a, relinked = hand.refresh("y", [S, N.upper(), Y])  # a copied turn changed
    assert relinked is None and hand.lineage("y") is None
    _g, _a, relinked = hand.refresh("w", [S, N, Y, E])
    assert relinked is None and hand.lineage("w") is None  # never followed: never recorded
    hand.add("v", [S, N, Y], link=LINK)
    own = {"of": "y", "shared_turns": 1, "reason": "shared prefix"}
    _g, _a, relinked = hand.refresh("v", [S, N, Y, E], link=own)  # the batch proved its own
    assert relinked is None and hand.lineage("v") == own
    hand.add("u", [S, N, Y], link=LINK)
    _g, _a, relinked = hand.refresh("u", [S, N, Y, E], also=["x"])  # the copy is re-read too
    assert relinked is None and hand.lineage("u") is None


def test_a_kept_link_never_closes_a_cycle(hand: Board) -> None:
    hand.add("x", [S, N, X])
    hand.add("y", [S, N, Y], link=LINK)
    with immediate(hand.conn):  # a cycle the copy's own record would close again
        hand.conn.execute("UPDATE conversations SET metadata_json = ? WHERE conv_id = 'x'", (
            json.dumps({"lineage": {"of": "y", "shared_turns": 2, "reason": "shared prefix"}}),))
    _g, _a, relinked = hand.refresh("y", [S, N, Y, E])
    assert relinked is None and hand.lineage("y") is None


def test_a_hold_over_an_unproven_link_is_never_recorded(hand: Board) -> None:
    hand.add("x", [S, "changed", X])  # x no longer holds the reply y's link claims
    hand.add("y", [S, N, Y], link=LINK)
    hand.withdraw("x", 1, 1)
    held = {(c.start, c.end, c.doubt) for c in copied.view(hand.conn).of(hand.conn, "y")}
    assert held == {(1, 1, True)}  # withheld on y while unproven: judged on every read
    _g, added, _r = hand.refresh("x", [E, S, "changed", X])
    assert added == {} and hand.rows("y") == set()


def test_what_still_covers_a_block_the_copy_received() -> None:
    def block(start: int, end: int, ref: str | None = None, doubt: bool = False) -> copied.Copy:
        return copied.Copy(start, end, "NOISE_COHORT", "2026-04-02T08:00:00Z", ref,
                           ref is not None, doubt)

    cite = "x:0-0#0-5@0123abcd"
    assert wr._still(block(0, 1), block(0, 0)) and wr._still(block(0, 0), block(0, 0, cite))
    assert wr._still(block(0, 0, cite), block(0, 0, cite))
    assert not wr._still(block(0, 0, cite), block(0, 0))  # an excerpt never covers a turn
    assert not wr._still(block(0, 0, "x:0-0#1-5@0123abcd"), block(0, 0, cite))
    assert not wr._still(block(1, 1), block(0, 1)) and not wr._still(block(0, 0), block(0, 1))
    assert not wr._still(block(0, 1, doubt=True), block(0, 0))  # judged again on each read


def test_reach_answers_the_closure_of_the_asked_conversations_only(hand: Board) -> None:
    hand.add("x", [S, N, X])
    hand.add("y", [S, N, Y], link=LINK)
    hand.add("z", [S, N, Y])  # the same words and times, no recorded link: independent
    hand.add("w", [S, N, Y], project="q", link=LINK)  # another compartment
    hand.withdraw("y", 0, 1)
    view = copied.view(hand.conn)
    expected = {"x": view.of(hand.conn, "x")}
    assert [(c.start, c.end) for c in expected["x"]] == [(0, 1)]
    assert view.reach(hand.conn, ["y"]) == expected == view.reach(hand.conn, ["x", "y"])
    assert view.reach(hand.conn, ["z"]) == {} and view.reach(hand.conn, ["w"]) == {}
    assert copied.CopyView(empty=True).reach(hand.conn, ["y"]) == {}


# -- cost: unrelated compartments add no work to a refresh -------------------------------------
def _unrelated(conn: sqlite3.Connection, count: int) -> None:
    """``count`` other compartments, each a linked pair with a withdrawal on the copy."""
    with immediate(conn):
        for i in range(count):
            for side in ("x", "y"):
                conv = f"u{i}-{side}"
                meta = ({"lineage": {"of": f"u{i}-x", "shared_turns": 2,
                                     "reason": "shared prefix"}} if side == "y" else {})
                conn.execute("INSERT INTO conversations (conv_id, store_id, native_id, "
                             "project_key, turn_count, metadata_json) VALUES (?, 's', ?, ?, 3, ?)",
                             (conv, conv, f"other-{i}", json.dumps(meta)))
                for j, text in enumerate((S, N, f"{side}-{i}")):
                    conn.execute("INSERT INTO events (event_id, conv_id, turn_index, author_kind, "
                                 "ts, text_hash) VALUES (?, ?, ?, 'human_typed', ?, ?)",
                                 (f"{conv}-{j}", conv, j, f"2026-04-02T08:00:{j:02d}Z",
                                  _digest(text)))
            conn.execute("INSERT INTO edges (src_id, dst_id, kind, created_at) VALUES "
                         "(?, ?, 'fork', 'now')", (f"u{i}-y", f"u{i}-x"))
            record_evidence(conn, f"u{i}-y", 0, 0, reason="NOISE_COHORT")


def _meter(patch: pytest.MonkeyPatch, conn: sqlite3.Connection, tally: dict[str, int],
           owner: Any, name: str) -> None:
    """Count the statements and SQLite steps ``owner.name`` runs on ``conn``."""
    real = getattr(owner, name)

    def run(*args: Any, **kwargs: Any) -> Any:
        def step() -> int:
            tally["steps"] += 100
            return 0

        def statement(_sql: str) -> None:
            tally["statements"] += 1

        conn.set_trace_callback(statement)
        conn.set_progress_handler(step, 100)
        try:
            return real(*args, **kwargs)
        finally:
            conn.set_trace_callback(None)
            conn.set_progress_handler(None, 0)

    patch.setattr(owner, name, run)


def test_unrelated_compartments_add_no_work_to_a_refresh(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Statements and SQLite steps of what a refresh does for copies (the pin's closure,
    the recorded links, relink and finish) are those of the refreshed compartment alone,
    however many other compartments hold linked branches and withdrawals."""
    measured: dict[int, dict[str, int]] = {}
    for count in (2, 400):
        board = Board(tmp_path / f"board-{count}")
        tally = {"statements": 0, "steps": 0}
        try:
            board.add("x", [S, N, X])
            board.add("y", [S, N, Y], link=LINK)
            board.withdraw("y", 0, 0)
            _unrelated(board.conn, count)
            with monkeypatch.context() as patch:
                for owner, name in ((copied.CopyView, "reach"), (wr.RefreshGuard, "relink"),
                                    (wr.RefreshGuard, "finish"), (wr, "links_before")):
                    _meter(patch, board.conn, tally, owner, name)
                _g, added, _r = board.refresh("y", [E, S, N, Y])
            assert added == {"x": ((0, 0),)}
            assert {r[0] for r in board.conn.execute(
                "SELECT DISTINCT conv_id FROM evidence_suppressions WHERE cohort = ?",
                (PEER,))} == {"x"}  # no other compartment gained a row
        finally:
            board.conn.close()
        measured[count] = tally
    small, large = measured[2], measured[400]
    assert large["statements"] == small["statements"] > 0, measured
    assert large["steps"] <= 2 * small["steps"], measured


def test_utc_now_iso_strictly_monotonic_under_coarse_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Even when wall-clock time_ns repeats (Windows py3.11/3.12 15.6ms ticks), timestamps order."""
    from aitopsy.board import connection

    frozen = 1_797_768_000_123_456_000
    monkeypatch.setattr(connection.time, "time_ns", lambda: frozen)
    monkeypatch.setattr(connection, "_last_utc_us", 0)
    stamps = [connection.utc_now_iso() for _ in range(5)]
    assert stamps == sorted(set(stamps)) and len(stamps) == 5
    assert stamps[0] == "2026-12-20T12:00:00.123456Z"
    assert stamps[1] == "2026-12-20T12:00:00.123457Z"
