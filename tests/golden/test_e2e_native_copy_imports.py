"""Golden: a native message copied into a session imported by a later plan stays withdrawn.

Claude Code sessions of one project, each imported by its own plan from its own folder: a
resumed or forked session repeats the earlier one's leading messages with their provider
message ids, times and text, and the earlier folder is not scanned again or is gone. A
withdrawal on any copy holds the same messages on every other copy -- each run's work
claims, ``show`` and ``show --run`` -- in both directions, in any import order and for
three branches imported one at a time. Each branch's own ending, other message ids,
another time, another project, changed text, a session without message ids and a web
export of the same messages stay available. No message id is stored or shown, and an
unchanged, repeated or retried import keeps one link.
"""

from __future__ import annotations

import contextlib
import io
import json
import shutil
import sqlite3
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from aitopsy.cli import run as cli_run
from aitopsy.pipeline import native_copies, parse_data_block

ASK = "Archive the kestrel timesheets in src/kestrel.py for eleven weeks after payroll."
REPLY = "The quarry rota keeps every driver shift in data/quarry.csv sorted by depot."
FOLLOW = "Mirror the bramble invoices in src/bramble.py before the monthly close."
ENDS = {name: f"Branch {name} files the {word} summary in reports/{name}.csv this week."
        for name, word in (("a", "saffron"), ("b", "cobalt"), ("c", "juniper"))}
Row = tuple[str | None, str, str, str]  # (message id, role, text, timestamp)


def mid(n: int) -> str:
    return f"3b9d6a2e-51c4-4f7a-8e2d-{n:012x}"


def ts(minute: int, second: int = 0, day: int = 21) -> str:
    return f"2026-05-{day:02d}T10:{minute:02d}:{second:02d}Z"


OPENING: list[Row] = [(mid(1), "user", ASK, ts(0)), (mid(2), "assistant", REPLY, ts(0, 5))]
BRANCH: dict[str, list[Row]] = {  # a and b share three messages, c two with either
    "a": [*OPENING, (mid(3), "user", FOLLOW, ts(1)), (mid(4), "assistant", ENDS["a"], ts(1, 5))],
    "b": [*OPENING, (mid(3), "user", FOLLOW, ts(1)), (mid(5), "assistant", ENDS["b"], ts(2))],
    "c": [*OPENING, (mid(6), "user", ENDS["c"], ts(3))],
}
SESSION = {"a": 1, "b": 2, "c": 3}


def shared(x: str, y: str) -> int:
    count = 0
    for left, right in zip(BRANCH[x], BRANCH[y], strict=False):
        if left != right:
            break
        count += 1
    return count


class Profile:
    def __init__(self, root: Path) -> None:
        self.root, self.state, self.config = root, root / "state", root / "config.toml"
        root.mkdir(parents=True, exist_ok=True)
        self.config.write_text(
            '[inference]\nmode="work_pull"\nworker_lane="private"\n'
            '[sink]\nkind="sqlite"\ndestination=' + json.dumps(str(root / "knowledge.sqlite"))
            + "\n[sink.options]\naccept_private=true\n", encoding="utf-8")
        self.outputs: list[str] = []

    def cli(self, *args: str, ok: bool = True) -> dict[str, Any]:
        out = io.StringIO()
        argv = ["--json", "--state-dir", str(self.state), "--config", str(self.config), *args]
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli_run(argv, out=out)
        self.outputs.append(out.getvalue())
        reply = json.loads(out.getvalue())
        if ok:
            assert code == 0, (args[0], reply)
            return reply["data"]
        return reply.get("data") if code == 0 else {"refused": code}

    def rows(self, sql: str, *params: Any, db: str = "blackboard") -> list[tuple[Any, ...]]:
        uri = (self.state / f"{db}.sqlite").as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as conn:
            return [tuple(r) for r in conn.execute(sql, params)]

    def session(self, folder: Path, name: str, rows: Sequence[Row], *,
                cwd: str = "repo") -> Path:
        sid = f"{SESSION.get(name, 9):08x}-6f1e-4c3b-9a2d-5e4f3a2b1c0d"
        path = folder / ".claude" / "projects" / "demo" / f"{sid}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        (self.root / cwd).mkdir(exist_ok=True)
        lines = []
        for uid, role, text, stamp in rows:
            record: dict[str, Any] = {"type": role, "sessionId": sid, "timestamp": stamp,
                                      "cwd": str(self.root / cwd),
                                      "message": {"role": role, "content": text}}
            if uid is not None:
                record["uuid"] = uid
            lines.append(json.dumps(record) + "\n")
        path.write_text("".join(lines), encoding="utf-8")
        return path

    def plan(self, folder: Path) -> str:
        return str(self.cli("plan-run", "--root", str(folder))["plan_id"])

    def conv(self, name: str) -> str:
        sid = f"{SESSION.get(name, 9):08x}-6f1e-4c3b-9a2d-5e4f3a2b1c0d"
        (cid,) = [r[0] for r in self.rows("SELECT conv_id FROM conversations WHERE native_id = ?",
                                          sid)]
        return str(cid)

    def meta(self, cid: str) -> dict[str, Any]:
        (raw,) = self.rows("SELECT metadata_json FROM conversations WHERE conv_id = ?", cid)[0]
        return dict(json.loads(raw))

    def key(self, cid: str) -> str:
        (found,) = {r[0] for r in self.rows(
            "SELECT project_key FROM conversations WHERE conv_id = ?", cid)}
        return str(found)

    def spans(self) -> dict[tuple[str, int], str]:
        return {(str(c), int(i)): str(r) for c, i, r in self.rows(
            "SELECT conv_id, turn_index, span_ref FROM projection_turns", db="projection")}

    def offered(self, run_id: str) -> set[tuple[str, int]]:
        seen: set[tuple[str, int]] = set()
        for _ in range(20):
            lease = self.cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
            if not lease:
                return seen
            for unit in parse_data_block(lease["messages"][-1]["content"])["units"]:
                seen |= {(unit["conv_id"], int(r["turn"])) for r in unit["turns"]}
        raise AssertionError("work never drained")

    def opens(self, span: str, run_id: str | None = None, key: str | None = None) -> bool:
        extra = ["--run", run_id, "--project", str(key)] if run_id else []
        reply = self.cli("show", span, *extra, ok=False)
        return bool(reply and reply.get("verified"))

    def visible(self, name: str, run_id: str) -> tuple[set[int], set[int], set[int]]:
        """Turns of ``name`` its run's workers get, ``show`` opens and ``show --run`` opens."""
        cid, spans = self.conv(name), self.spans()
        turns = sorted(t for c, t in spans if c == cid)
        return ({t for c, t in self.offered(run_id) if c == cid},
                {t for t in turns if self.opens(spans[cid, t])},
                {t for t in turns if self.opens(spans[cid, t], run_id, self.key(cid))})


def test_unchanged_pre_key_source_is_rebuilt_before_a_later_fork(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    from aitopsy.pipeline import delta_sources, incremental

    p = Profile(tmp_path / "profile")
    first, later = tmp_path / "first", tmp_path / "later"
    p.session(first, "a", BRANCH["a"])
    with monkeypatch.context() as old:
        old.setattr(native_copies, "message_key", lambda *_args: None)
        old.setattr(incremental, "NORMALIZE_VERSION", "norm.v5")
        old.setattr(delta_sources, "NORMALIZE_VERSION", "norm.v5")
        first_run = p.plan(first)
    a = p.conv("a")
    text = "SELECT meta_json FROM events WHERE conv_id=? AND turn_index=0"
    assert "message_key" not in json.loads(p.rows(text, a)[0][0])
    p.cli("suppress", "--evidence", f"{a}:1-1", "--reason", "OPERATOR_RETRACT")
    p.plan(first)  # No byte in the source changed after the first plan.
    assert "message_key" in json.loads(p.rows(text, a)[0][0])
    p.session(later, "b", BRANCH["b"])
    run = p.plan(later)
    assert p.visible("b", run) == ({0, 2, 3},) * 3
    assert not p.opens(p.spans()[a, 1], first_run, p.key(a))


def expect(name: str, withdrawn: str, turns: Sequence[int]) -> set[int]:
    """Turns of ``name`` that are the very messages withdrawn on ``withdrawn``."""
    every = set(range(len(BRANCH[name])))
    if name == withdrawn:
        return every - set(turns)
    return every - {t for t in turns if t < shared(name, withdrawn)}


# -- two copies, every import order and direction --------------------------------------
@pytest.mark.parametrize(("first", "target", "when", "turns"), [
    ("a", "a", "before", (0,)), ("a", "b", "after", (0,)), ("a", "a", "after", (1, 2)),
    ("b", "b", "before", (1, 2)), ("b", "a", "after", (0,)), ("b", "b", "after", (3,)),
    ("a", "a", "before", (0, 1, 2, 3))])
def test_a_copy_imported_by_a_later_plan_shares_the_withdrawal(
        tmp_path: Path, first: str, target: str, when: str, turns: tuple[int, ...]) -> None:
    p = Profile(tmp_path / "p")
    second = "b" if first == "a" else "a"
    runs: dict[str, str] = {}

    def withdraw() -> None:
        cid = p.conv(target)
        span = (["--conv-ids", cid] if len(turns) == len(BRANCH[target]) else
                ["--evidence", f"{cid}:{min(turns)}-{max(turns)}"])
        p.cli("suppress", *span, "--reason", "BIO_CORRECTION")

    for step, name in enumerate((first, second)):
        folder = tmp_path / f"folder{step}"
        p.session(folder, name, BRANCH[name])
        runs[name] = p.plan(folder)
        if step == 0 and when == "before":
            withdraw()
    if when == "after":
        withdraw()
    later = p.meta(p.conv(second))["lineage"]
    assert later == {"of": p.conv(first), "shared_turns": 3, "reason": native_copies.REASON}
    for name in ("a", "b"):
        want = expect(name, target, turns)
        assert p.visible(name, runs[name]) == (want, want, want), name


@pytest.mark.parametrize("target", ["a", "b"])
def test_search_never_lists_a_withdrawn_message_from_either_copy(
        tmp_path: Path, target: str) -> None:
    p = Profile(tmp_path / "p")
    for step, name in enumerate("ab"):
        p.session(tmp_path / f"folder{step}", name, BRANCH[name])
        p.plan(tmp_path / f"folder{step}")
    key = p.key(p.conv("a"))

    def hits(query: str) -> str:
        return json.dumps(p.cli("search", query, "--project", key, "--max-lane", "private"))

    assert p.conv("a") in hits("kestrel timesheets") and p.conv("b") in hits("kestrel timesheets")
    p.cli("suppress", "--evidence", f"{p.conv(target)}:0-0", "--reason", "BIO_CORRECTION")
    found = hits("kestrel timesheets")
    assert p.conv("a") not in found and p.conv("b") not in found
    kept = hits("bramble invoices")  # a shared typed message nobody withdrew
    assert p.conv("a") in kept and p.conv("b") in kept


# -- three branches, each imported alone -----------------------------------------------
@pytest.mark.parametrize("order", ["abc", "cba", "bca"])
@pytest.mark.parametrize(("target", "turns"), [
    ("c", (1,)), ("a", (2,)), ("b", (3,)), ("a", (0, 1, 2, 3)), ("c", (0, 1, 2))])
def test_three_branches_imported_one_at_a_time(
        tmp_path: Path, order: str, target: str, turns: tuple[int, ...]) -> None:
    p = Profile(tmp_path / "p")
    runs = {}
    for step, name in enumerate(order):
        folder = tmp_path / f"folder{step}"
        p.session(folder, name, BRANCH[name])
        runs[name] = p.plan(folder)
    linked = sorted(name for name in order if p.meta(p.conv(name)).get("lineage"))
    assert len(linked) == 2 and order[0] not in linked  # one owner, two recorded copies
    cid = p.conv(target)
    whole = len(turns) == len(BRANCH[target])
    p.cli("suppress", *(["--conv-ids", cid] if whole else
                        ["--evidence", f"{cid}:{min(turns)}-{max(turns)}"]),
          "--reason", "BIO_CORRECTION")
    for name in order:
        want = expect(name, target, turns)
        offered, current, frozen = p.visible(name, runs[name])
        assert offered == current == frozen == want, (name, offered, current, frozen)


# -- the earlier folder is gone ----------------------------------------------------------
def test_the_copy_keeps_the_withdrawal_after_the_earlier_folder_is_gone(tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    first, second = tmp_path / "first", tmp_path / "second"
    p.session(first, "a", BRANCH["a"])
    run_a = p.plan(first)
    p.cli("suppress", "--evidence", f"{p.conv('a')}:1-1", "--reason", "BIO_CORRECTION")
    shutil.rmtree(first)
    p.session(second, "b", BRANCH["b"])
    run_b = p.plan(second)
    assert p.visible("b", run_b) == ({0, 2, 3},) * 3
    again = p.plan(second)  # read again, unchanged, without the original
    assert p.visible("b", again) == ({0, 2, 3},) * 3
    grown = [*BRANCH["b"], (mid(7), "user", "Close the branch b review today.", ts(4))]
    p.session(second, "b", grown)
    later = p.plan(second)
    assert p.visible("b", later) == ({0, 2, 3, 4},) * 3
    assert p.meta(p.conv("b"))["lineage"]["of"] == p.conv("a")
    # A withdrawal on the copy reaches the original whose folder is gone, in its own run.
    p.cli("suppress", "--evidence", f"{p.conv('b')}:0-0", "--reason", "BIO_CORRECTION")
    assert p.visible("a", run_a) == ({2, 3},) * 3


# -- what never proves a copy ------------------------------------------------------------
def _control(p: Profile, mode: str, folder: Path) -> None:
    rows = list(BRANCH["b"])
    if mode == "other ids":
        rows = [(mid(100 + i), role, text, stamp) for i, (_u, role, text, stamp) in
                enumerate(rows)]
    elif mode == "later":
        rows = [(uid, role, text, stamp.replace("-21T", "-22T")) for uid, role, text, stamp in
                rows]
    elif mode == "changed text":
        rows[0] = (rows[0][0], rows[0][1], ASK.replace("eleven", "twelve"), rows[0][3])
    elif mode == "no ids":
        rows = [(None, role, text, stamp) for _u, role, text, stamp in rows]
    if mode == "export":
        archive = p.root / "claude.zip"
        with zipfile.ZipFile(archive, "w") as z:
            z.writestr("conversations.json", json.dumps([{
                "uuid": "0b1c2d3e-4f5a-4b6c-8d7e-9f0a1b2c3d4e", "name": "Kestrel",
                "chat_messages": [{"uuid": uid, "sender": "human" if role == "user" else role,
                                   "text": text, "created_at": stamp}
                                  for uid, role, text, stamp in rows]}]))
            z.writestr("users.json", "[]")
        p.cli("import-export", str(archive))
        folder.mkdir()
        return
    p.session(folder, "b", rows, cwd="elsewhere" if mode == "elsewhere" else "repo")


@pytest.mark.parametrize("mode", ["other ids", "later", "elsewhere", "changed text", "no ids",
                                  "export"])
def test_independent_sessions_stay_available(tmp_path: Path, mode: str) -> None:
    p = Profile(tmp_path / "p")
    first, second = tmp_path / "first", tmp_path / "second"
    p.session(first, "a", [(None if mode == "no ids" else u, r, t, s)
                           for u, r, t, s in BRANCH["a"]])
    p.plan(first)
    p.cli("suppress", "--evidence", f"{p.conv('a')}:0-0", "--reason", "BIO_CORRECTION")
    before = {p.conv("a")}
    _control(p, mode, second)
    run_id = p.plan(second)
    (other,) = {str(r[0]) for r in p.rows("SELECT conv_id FROM conversations")} - before
    spans = p.spans()
    assert {t for c, t in p.offered(run_id) if c == other} == {0, 1, 2, 3}
    assert all(p.opens(spans[other, t]) for t in range(4))
    assert not p.meta(other).get("lineage") and not p.rows("SELECT * FROM edges")


def test_a_changed_message_ends_the_copy_and_a_changed_original_keeps_the_rest(
        tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    first, second = tmp_path / "first", tmp_path / "second"
    p.session(first, "a", BRANCH["a"])
    run_a = p.plan(first)
    edited = [OPENING[0], (mid(2), "assistant", REPLY.replace("depot", "route"), ts(0, 5)),
              (mid(8), "user", "Branch b asks for the sorrel figures instead.", ts(2, 30))]
    p.session(second, "b", edited)  # same id and time, other words: another message
    run_b = p.plan(second)
    assert p.meta(p.conv("b"))["lineage"]["shared_turns"] == 1
    p.cli("suppress", "--evidence", f"{p.conv('a')}:1-1", "--reason", "BIO_CORRECTION")
    p.cli("suppress", "--evidence", f"{p.conv('b')}:0-0", "--reason", "BIO_CORRECTION")
    assert p.visible("b", run_b) == ({1, 2},) * 3  # its reply is not the withdrawn one
    assert p.visible("a", run_a) == ({2, 3},) * 3  # the request withdrawn on the copy
    # The original changes after the link was recorded: the still-proven turn stays held.
    p.session(first, "a", [*OPENING, (mid(3), "user", FOLLOW.replace("monthly", "weekly"),
                                      ts(1)), BRANCH["a"][3]])
    again = p.plan(first)
    assert p.visible("a", again) == ({2, 3},) * 3


# -- no message id is kept, and repeated imports keep one link ---------------------------
def test_no_message_id_is_stored_or_shown(tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    for step, name in enumerate("ab"):
        p.session(tmp_path / f"folder{step}", name, BRANCH[name])
        run_id = p.plan(tmp_path / f"folder{step}")
    p.cli("suppress", "--evidence", f"{p.conv('a')}:3-3", "--reason", "BIO_CORRECTION")
    for span in p.spans().values():
        p.cli("show", span, ok=False)
    p.offered(run_id)
    p.cli("search", "kestrel timesheets", "--project", p.key(p.conv("b")),
          "--max-lane", "private")
    ids = {mid(n) for n in range(1, 8)}
    keys = {json.loads(m).get(native_copies.META_KEY) for (m,) in p.rows(
        "SELECT meta_json FROM events")}
    assert len(keys - {None}) == 5 and all(len(k) == 32 for k in keys - {None})
    for name in ("blackboard", "projection"):
        with contextlib.closing(sqlite3.connect(p.state / f"{name}.sqlite")) as conn:
            dump = "\n".join(conn.iterdump())
        assert not any(i in dump or i.replace("-", "") in dump for i in ids), name
    assert not any(i in out for out in p.outputs for i in ids)


def test_unchanged_repeated_and_retried_imports_keep_one_link(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    p = Profile(tmp_path / "p")
    first, second = tmp_path / "first", tmp_path / "second"
    p.session(first, "a", BRANCH["a"])
    p.plan(first)
    p.cli("suppress", "--evidence", f"{p.conv('a')}:0-0", "--reason", "BIO_CORRECTION")
    p.session(second, "b", BRANCH["b"])
    real = native_copies.link

    def fail(*_args: Any, **_kwargs: Any) -> Any:
        raise sqlite3.OperationalError("disk I/O error (synthetic)")

    monkeypatch.setattr(native_copies, "link", fail)
    assert p.cli("plan-run", "--root", str(second), ok=False) == {"refused": 1}
    assert p.rows("SELECT conv_id FROM conversations") == [(p.conv("a"),)]  # nothing of b
    assert not p.rows("SELECT * FROM edges")
    monkeypatch.setattr(native_copies, "link", real)
    runs = [p.plan(second), p.plan(second), p.plan(first), p.plan(second)]
    cid = p.conv("b")
    assert p.meta(cid)["lineage"] == {"of": p.conv("a"), "shared_turns": 3,
                                      "reason": native_copies.REASON}
    assert p.rows("SELECT src_id, dst_id, kind FROM edges") == [(cid, p.conv("a"), "fork")]
    rows = p.rows("SELECT conv_id, turn_start, turn_end FROM evidence_suppressions "
                  "ORDER BY conv_id")
    assert all(start == end == 0 for _c, start, end in rows)
    for run_id in runs[:2] + runs[3:]:
        assert {t for c, t in p.offered(run_id) if c == cid} == {1, 2, 3}
