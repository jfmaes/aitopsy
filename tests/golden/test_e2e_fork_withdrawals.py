"""Golden: a withdrawn turn shared by copies of a conversation stays withdrawn in every copy.

Synthetic ChatGPT exports (an archive and an unpacked folder) whose branches share their
opening messages -- two endings after the shared reply plus a nested third fork -- and
native Claude Code sessions that fork or resume a recorded session. A withdrawal on any
branch, in either direction, is honoured on every copy of the same message by the real
CLI: work claims, ``show``, ``show --run``, ``search`` and ``review-signals``, a lease
claimed before the withdrawal, a sibling imported later, an owner that leaves the export,
an older run's pins and a fresh private profile the withdrawal was carried into. Each
branch's own ending, the same words in another project or at another time, and
unrelated sessions stay available.
"""

from __future__ import annotations

import contextlib
import hashlib
import io
import json
import sqlite3
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from aitopsy.cli import run as cli_run
from aitopsy.pipeline import parse_data_block

SHARED = "Retain the firecrest invoices for six months in src/invoices.py unless accounts close."
REPLY = "The county council validates every vendor registration form using src/validation.py."
FOLLOW = "Also keep the sunflower export as plain text in src/sunflower.py for the shop report."
ENDS = {
    "a": "Add the tangerine forecast to this quarter's sales workbook in reports/forecast.csv.",
    "b": "The garden inventory in assets/fuchsia.csv records both seeds and mature plants.",
    "c1": "The mountain forecast uses src/summit.py to calculate the current visibility.",
    "c2": "The harbour schedule lists every ferry departure in data/harbour.csv by the hour.",
    "d": "The orchard ledger tracks each pear harvest in data/orchard.csv for the season.",
}
# Node paths of every branch: a turn is the same message wherever its path prefix matches.
PATHS = {
    "a": ["request", "near", "a"],
    "b": ["request", "near", "b"],
    "c1": ["request", "near", "follow", "c1"],
    "c2": ["request", "near", "follow", "c2"],
    "d": ["request", "near", "d"],
}
TEXT = {"request": SHARED, "near": REPLY, "follow": FOLLOW, **ENDS}


class Profile:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.state = root / "state"
        self.config = root / "config.toml"
        root.mkdir(parents=True, exist_ok=True)
        self.config.write_text(
            '[inference]\nmode="work_pull"\nworker_lane="private"\n'
            '[sink]\nkind="sqlite"\ndestination=' + json.dumps(str(root / "knowledge.sqlite"))
            + "\n[sink.options]\naccept_private=true\n", encoding="utf-8")

    def cli(self, *args: str, ok: bool = True) -> dict[str, Any]:
        out = io.StringIO()
        argv = ["--json", "--state-dir", str(self.state), "--config", str(self.config), *args]
        with contextlib.redirect_stderr(io.StringIO()):
            code = cli_run(argv, out=out)
        reply = json.loads(out.getvalue())
        if ok:
            assert code == 0, (args[0], reply)
            return reply["data"]
        return reply.get("data") if code == 0 else {"refused": code, **reply.get("error", {})}

    def rows(self, sql: str, *params: Any) -> list[tuple[Any, ...]]:
        uri = (self.state / "blackboard.sqlite").as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
            return [tuple(r) for r in db.execute(sql, params)]

    def spans(self) -> dict[tuple[str, int], str]:
        uri = (self.state / "projection.sqlite").as_uri() + "?mode=ro"
        with contextlib.closing(sqlite3.connect(uri, uri=True)) as db:
            return {(c, int(i)): str(r) for c, i, r in db.execute(
                "SELECT conv_id, turn_index, span_ref FROM projection_turns")}

    def offered(self, run_id: str) -> set[tuple[str, int]]:
        """Every (conversation, turn) any work claim of ``run_id`` shows a worker."""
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


def mapping(branches: Sequence[str]) -> dict[str, Any]:
    nodes: dict[str, dict[str, Any]] = {}
    for name in branches:
        path = PATHS[name]
        for depth, node in enumerate(path):
            entry = nodes.setdefault(node, {
                "id": node, "parent": path[depth - 1] if depth else None, "children": [],
                "message": {"id": node, "author": {"role": "assistant" if node in (
                    "near", *ENDS) else "user"}, "create_time": 1704110400 + 10 * depth + (
                    sorted(ENDS).index(node) if node in ENDS else 0),
                    "content": {"content_type": "text", "parts": [TEXT[node]]}}})
            if depth + 1 < len(path) and path[depth + 1] not in entry["children"]:
                entry["children"].append(path[depth + 1])
    return nodes


def export(branches: Sequence[str], current: str) -> list[dict[str, Any]]:
    return [{"id": "invoice-test", "title": "Invoice trial", "create_time": 1704110400,
             "mapping": mapping(branches), "current_node": current}]


def natives(p: Profile) -> dict[str, str]:
    """Branch name -> conv id (the main branch holds the conversation id itself)."""
    found = dict(p.rows("SELECT native_id, conv_id FROM conversations"))
    out = {}
    for name in ENDS:
        cid = found.get(f"invoice-test~{name}")
        if cid is not None:
            out[name] = cid
    main = found.get("invoice-test")
    if main is not None:
        ends = {r[0] for r in p.rows("SELECT text_hash FROM events WHERE conv_id = ? "
                                     "AND turn_index = (SELECT MAX(turn_index) FROM events "
                                     "WHERE conv_id = ?)", main, main)}
        for name in ENDS:
            if hashlib.sha256(ENDS[name].encode()).hexdigest() in ends:
                out[name] = main
    return out


def hidden(withdrawn: dict[str, set[int]], present: Sequence[str]) -> set[tuple[str, int]]:
    """Expected withheld (branch, turn): the same message as a withdrawn turn anywhere."""
    return {(other, turn) for name, turns in withdrawn.items() for turn in turns
            for other in present
            if turn < len(PATHS[other]) and PATHS[other][:turn + 1] == PATHS[name][:turn + 1]}


def archive_profile(root: Path, branches: Sequence[str] = ("a", "b", "c1", "c2"),
                    current: str = "b") -> tuple[Profile, str, dict[str, str], str]:
    p = Profile(root)
    zipped = root / "trial.zip"
    with zipfile.ZipFile(zipped, "w") as z:
        z.writestr("conversations.json", json.dumps(export(branches, current)))
    p.cli("import-export", str(zipped))
    (root / "sources").mkdir(exist_ok=True)
    run_id = p.cli("plan-run", "--root", str(root / "sources"))["plan_id"]
    ids = natives(p)
    assert sorted(ids) == sorted(branches)
    (key,) = {r[0] for r in p.rows("SELECT project_key FROM conversations")}
    return p, run_id, ids, key


# -- every direction, range and fork depth through the real CLI ------------------------------
CASES = [
    ("b", "range", {0}), ("a", "range", {0}), ("c2", "range", {1}), ("c1", "range", {2}),
    ("c1", "unique", {3}), ("a", "unique", {2}), ("c2", "whole", None), ("b", "whole", None),
    ("a", "control", set()),
]


@pytest.mark.parametrize(("target", "mode", "turns"), CASES)
def test_every_copy_of_a_withdrawn_turn_is_withheld_and_endings_stay(
        tmp_path: Path, target: str, mode: str, turns: set[int] | None) -> None:
    p, run_id, ids, key = archive_profile(tmp_path / "p")
    lineage = {cid: json.loads(meta).get("lineage") for cid, meta in p.rows(
        "SELECT conv_id, metadata_json FROM conversations")}
    assert sum(1 for v in lineage.values() if v) == 3  # one owner, three recorded copies
    withdrawn = {target: set(range(len(PATHS[target]))) if turns is None else turns}
    if mode == "whole":
        p.cli("suppress", "--conv-ids", ids[target], "--reason", "BIO_CORRECTION")
    elif turns:
        (turn,) = turns
        p.cli("suppress", "--evidence", f"{ids[target]}:{turn}-{turn}", "--reason",
              "BIO_CORRECTION")
    expect = hidden(withdrawn, list(ids))
    everything = {(name, t) for name in ids for t in range(len(PATHS[name]))}
    claimed = p.offered(run_id)
    offered = {(name, t) for name, cid in ids.items() for (c, t) in claimed if c == cid}
    assert offered == everything - expect
    spans = p.spans()
    for name, cid in ids.items():
        for turn in range(len(PATHS[name])):
            visible = (name, turn) not in expect
            assert p.opens(spans[cid, turn], run_id, key) is visible, (name, turn)
            assert p.opens(spans[cid, turn]) is visible, (name, turn)
    (store,) = {r[0] for r in p.rows("SELECT store_id FROM conversations")}
    signals = json.dumps(p.cli("review-signals", "--store", store, "--max-lane", "private"))
    if ("a", 0) in expect:  # a web archive's owner review never lists the copy either
        assert "firecrest" not in signals
    if mode in ("whole", "unique"):  # the other branches' endings remain reviewable
        kept = [n for n in ids if (n, len(PATHS[n]) - 1) not in expect]
        assert kept and all(p.opens(spans[ids[n], len(PATHS[n]) - 1]) for n in kept)


# -- a lease rendered before the withdrawal ----------------------------------------------
def test_a_lease_claimed_before_the_withdrawal_cannot_commit_the_copy(tmp_path: Path) -> None:
    p, run_id, _ids, _key = archive_profile(tmp_path / "p")
    leases = []
    for _ in range(10):
        lease = p.cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
        if not lease:
            break
        leases.append(lease)
    assert any(SHARED in json.dumps(lease) for lease in leases)
    owner = next(cid for cid, meta in p.rows("SELECT conv_id, metadata_json FROM conversations")
                 if not json.loads(meta).get("lineage"))
    p.cli("suppress", "--evidence", f"{owner}:0-0", "--reason", "BIO_CORRECTION")
    for lease in leases:
        units = parse_data_block(lease["messages"][-1]["content"])["units"]
        disps = []
        for unit in units:
            tail = unit["tail_challenge"]["turn"]
            first = next(r["text"] for r in unit["turns"] if r["turn"] == tail)
            cands = [{"quote_turn": r["turn"], "quote": r["text"], "claim": r["text"],
                      "anchors": [r["text"].split("src/")[1].split(".py")[0]
                                  if "src/" in r["text"] else r["text"].split()[1]],
                      "kind": "knowledge_doc"} for r in unit["turns"] if r["text"] == SHARED]
            disp: dict[str, Any] = {
                "unit": unit["unit"],
                "tail_receipt": {"turn": tail, "first_words": " ".join(first.split()[:8])},
                "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                              "intent": "Review", "outcome": "unknown"}]}
            if cands:
                disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=cands)
            else:
                disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                            gist_terms=unit["tail_challenge"]["gist_hints"][:3])
            disps.append(disp)
        path = tmp_path / "submit.json"
        path.write_text(json.dumps({"schema": "map.v1", "dispositions": disps}), encoding="utf-8")
        p.cli("work", "submit", lease["lease_id"], str(path), ok=False)
    assert p.rows("SELECT COUNT(*) FROM candidates WHERE claim LIKE '%firecrest%'") == [(0,)]
    assert all(turn != 0 for _cid, turn in p.offered(run_id))  # reissued without it


# -- mapped before the withdrawal: the fold, compile and review never use any copy -----------
def _honest(unit: dict[str, Any]) -> dict[str, Any]:
    """One grounded candidate per visible turn that names a path (map.v1 disposition)."""
    tail = unit["tail_challenge"]["turn"]
    first = next(r["text"] for r in unit["turns"] if r["turn"] == tail)
    cands = [{"quote_turn": r["turn"], "quote": r["text"], "claim": r["text"],
              "anchors": [next(w for w in r["text"].split() if "/" in w).rstrip(".")],
              "kind": "knowledge_doc", "bucket": "general_dev"}
             for r in unit["turns"] if r.get("quotable", True) and "/" in r["text"]]
    disp: dict[str, Any] = {
        "unit": unit["unit"],
        "tail_receipt": {"turn": tail, "first_words": " ".join(first.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Record the reports", "outcome": "unknown"}]}
    if cands:
        disp.update(state="MAPPED_SIGNAL", knowledge_verdict="SIGNAL", candidates=cands)
    else:
        disp.update(state="MAPPED_NO_SIGNAL", knowledge_verdict="NO_SIGNAL",
                    gist_terms=unit["tail_challenge"]["gist_hints"][:3])
    return disp


def test_candidates_mapped_before_the_withdrawal_never_fold_from_any_copy(
        tmp_path: Path) -> None:
    p, run_id, ids, _key = archive_profile(tmp_path / "p")
    _map_everything(p, run_id, tmp_path)
    mapped = p.rows("SELECT COUNT(*) FROM candidates WHERE claim LIKE '%firecrest%'")[0][0]
    assert mapped >= 2  # every branch offered its copy of the shared request
    p.cli("suppress", "--evidence", f"{ids['c2']}:0-0", "--reason", "BIO_CORRECTION")
    done = p.cli("run", "--plan", run_id)
    assert done["status"] == "COMPLETED", done
    statements = " ".join(r[0] for r in p.rows("SELECT statement FROM decision_records"))
    assert "firecrest" not in statements and "tangerine" in statements
    held = p.rows("SELECT COUNT(*) FROM project_folds WHERE payload_json LIKE "
                  "'%withdrawn_before_fold%'")[0][0]
    assert held >= mapped
    assert p.cli("verify", "--run", run_id, "--level", "all")["accounting"]["UNACCOUNTED"] == 0
    loss = json.dumps(p.cli("review-loss", "--run", run_id, "--limit", "50"))
    assert "firecrest" not in loss


def _map_everything(p: Profile, run_id: str, scratch: Path) -> None:
    for _ in range(20):
        lease = p.cli("work", "claim", "--worker", "fixture", "--run", run_id)["lease"]
        if not lease:
            return
        units = parse_data_block(lease["messages"][-1]["content"])["units"]
        path = scratch / "submit.json"
        path.write_text(json.dumps({"schema": "map.v1",
                                    "dispositions": [_honest(u) for u in units]}),
                        encoding="utf-8")
        assert p.cli("work", "submit", lease["lease_id"], str(path))["accepted"]
    raise AssertionError("work never drained")


def _delivered(p: Profile) -> list[str]:
    with contextlib.closing(sqlite3.connect(str(p.root / "knowledge.sqlite"))) as kb:
        return [str(body) for (body,) in kb.execute("SELECT body FROM documents")]


def test_knowledge_delivered_from_any_copy_is_retracted(tmp_path: Path) -> None:
    p, run_id, ids, _key = archive_profile(tmp_path / "p")
    _map_everything(p, run_id, tmp_path)
    assert p.cli("run", "--plan", run_id)["status"] == "COMPLETED"
    assert p.cli("sync")["ok"]
    cited = {ref.rsplit(":", 1)[0] for (ref,) in p.rows(
        "SELECT span_ref FROM artifact_evidence WHERE span_ref LIKE '%:0-0#%'")}
    assert {ids[n] for n in ("a", "b", "c1", "c2")} <= cited  # each branch delivered its copy
    assert sum("firecrest" in body for body in _delivered(p)) >= 4
    p.cli("suppress", "--evidence", f"{ids['c2']}:0-0", "--reason", "BIO_CORRECTION")
    synced = p.cli("sync")
    assert synced["ok"] and synced["retracted"] >= 4
    bodies = _delivered(p)
    assert not any("firecrest" in body for body in bodies)
    assert any("tangerine" in body for body in bodies)  # the branches' own endings stay
    assert len(p.rows("SELECT * FROM evidence_suppressions")) == 1


# -- the same compartment read again: a later sibling, then the owner leaves ---------------
def test_a_later_sibling_and_a_vanished_owner_keep_the_withdrawal(tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    folder = tmp_path / "p" / "sources" / "Downloads" / "export"
    folder.mkdir(parents=True)
    (folder / "chat.html").write_text("<html></html>", encoding="utf-8")

    def write(branches: Sequence[str], current: str) -> str:
        (folder / "conversations.json").write_text(json.dumps(export(branches, current)),
                                                   encoding="utf-8")
        return p.cli("plan-run", "--root", str(tmp_path / "p" / "sources"))["plan_id"]

    first = write(["a", "b"], "b")
    ids = natives(p)
    p.cli("suppress", "--evidence", f"{ids['a']}:0-0", "--reason", "BIO_CORRECTION")
    second = write(["a", "b", "d"], "b")  # normalized without its siblings: no recorded link
    ids = natives(p)
    meta = json.loads(p.rows("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                             ids["d"])[0][0])
    assert meta.get("lineage") is None  # the case the read-time proof exists for
    offered = p.offered(second)
    assert (ids["d"], 0) not in offered and (ids["d"], 2) in offered
    spans = p.spans()
    assert not p.opens(spans[ids["d"], 0]) and p.opens(spans[ids["d"], 2])
    third = write(["b", "d"], "b")  # the branch that holds the withdrawal leaves the export
    offered = p.offered(third)
    assert {t for c, t in offered if c in (ids["b"], ids["d"])} == {1, 2}
    assert not p.opens(p.spans()[ids["d"], 0]) and first != third


# -- native sessions: a fork and a resumed copy in one project, unrelated repeats elsewhere -
def _session(home: Path, sid: str, cwd: Path, rows: Sequence[tuple[str, str, str, str]]) -> None:
    folder = home / ".claude" / "projects" / "demo"
    folder.mkdir(parents=True, exist_ok=True)
    cwd.mkdir(parents=True, exist_ok=True)
    (folder / f"{sid}.jsonl").write_text("".join(json.dumps({
        "type": role, "uuid": uid, "sessionId": sid, "cwd": str(cwd), "timestamp": ts,
        "message": {"role": role, "content": text}}) + "\n" for uid, role, text, ts in rows),
        encoding="utf-8")


OPENING = [("u0", "user", SHARED, "2026-03-19T13:00:00Z"),
           ("u1", "assistant", REPLY, "2026-03-19T13:00:05Z")]


def test_native_fork_resume_and_a_later_repeat(tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    home, work = tmp_path / "home", tmp_path / "repo"
    _session(home, "11111111-1111-4111-8111-111111111111", work,
             [*OPENING, ("u2", "user", FOLLOW, "2026-03-19T13:01:00Z")])
    _session(home, "22222222-2222-4222-8222-222222222222", work,  # a fork after the reply
             [*OPENING, ("v2", "user", ENDS["d"], "2026-03-19T14:00:00Z")])
    _session(home, "33333333-3333-4333-8333-333333333333", work, OPENING)  # resumed copy
    _session(home, "55555555-5555-4555-8555-555555555555", work,  # typed again, later
             [("w0", "user", SHARED, "2026-03-20T09:00:00Z"),
              ("w1", "assistant", ENDS["c2"], "2026-03-20T09:00:05Z")])
    run_id = p.cli("plan-run", "--root", str(home))["plan_id"]
    by_sid = {sid[:8]: cid for cid, sid in p.rows("SELECT conv_id, native_id FROM conversations")}
    fork, keep, copy_, later = (by_sid[k * 8] for k in "2135")
    meta = json.loads(p.rows("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                             copy_)[0][0])
    assert meta.get("duplicate")  # the resumed copy is a proven duplicate, never mapped
    p.cli("suppress", "--evidence", f"{fork}:0-0", "--reason", "BIO_CORRECTION")
    offered = p.offered(run_id)
    for cid in (fork, keep):
        assert (cid, 0) not in offered and (cid, 1) in offered and (cid, 2) in offered
    assert (later, 0) in offered  # the same words typed at another time stay available
    spans = p.spans()
    assert not p.opens(spans[keep, 0]) and p.opens(spans[keep, 2]) and p.opens(spans[later, 0])
    (key,) = {r[0] for r in p.rows("SELECT project_key FROM conversations WHERE conv_id = ?",
                                    keep)}
    hits = json.dumps(p.cli("search", "firecrest invoices", "--project", key,
                            "--max-lane", "private"))
    assert keep not in hits and fork not in hits and later in hits
    # Withdrawn on the excluded duplicate: the sessions workers actually see hold it too.
    p.cli("suppress", "--evidence", f"{copy_}:1-1", "--reason", "OPERATOR_RETRACT")
    offered = p.offered(p.cli("plan-run", "--root", str(home))["plan_id"])
    assert all((cid, 1) not in offered for cid in (fork, keep))
    assert (later, 1) in offered


def test_a_native_fork_keeps_the_withdrawal_after_its_owner_disappears(tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    home, work = tmp_path / "home", tmp_path / "repo"
    owner_sid = "11111111-1111-4111-8111-111111111111"
    fork_sid = "22222222-2222-4222-8222-222222222222"
    _session(home, owner_sid, work, [*OPENING, ("u2", "user", FOLLOW, "2026-03-19T13:01:00Z"),
                                     ("u3", "assistant", ENDS["a"], "2026-03-19T13:01:05Z")])
    fork_rows = [*OPENING, ("v2", "user", ENDS["d"], "2026-03-19T14:00:00Z")]
    _session(home, fork_sid, work, fork_rows)
    p.cli("plan-run", "--root", str(home))
    by_sid = {sid: cid for cid, sid in p.rows("SELECT conv_id, native_id FROM conversations")}
    owner, fork = by_sid[owner_sid], by_sid[fork_sid]
    meta = json.loads(p.rows("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                             fork)[0][0])
    assert meta["lineage"]["of"] == owner  # the fork's own record is the only proof
    p.cli("suppress", "--evidence", f"{owner}:0-0", "--reason", "BIO_CORRECTION")
    (home / ".claude" / "projects" / "demo" / f"{owner_sid}.jsonl").unlink()
    _session(home, fork_sid, work,  # the fork grows and is read again without its owner
             [*fork_rows, ("v3", "assistant", ENDS["c2"], "2026-03-19T14:00:05Z")])
    again = p.cli("plan-run", "--root", str(home))["plan_id"]
    meta = json.loads(p.rows("SELECT metadata_json FROM conversations WHERE conv_id = ?",
                             fork)[0][0])
    # Appending to the fork preserves the previously proven two-turn opening.
    assert meta["lineage"]["of"] == owner
    assert meta["lineage"]["shared_turns"] == 2
    offered = {t for c, t in p.offered(again) if c == fork}
    assert offered == {1, 2, 3}
    assert not p.opens(p.spans()[fork, 0]) and p.opens(p.spans()[fork, 3])
    assert p.rows("SELECT turn_start, turn_end, reason, cohort FROM evidence_suppressions "
                  "WHERE conv_id = ?", fork) == [(0, 0, "BIO_CORRECTION",
                                                  "refresh-withdrawals:copy")]
    # A new withdrawal must still reach the peer whose source is no longer available.
    p.cli("suppress", "--evidence", f"{fork}:1-1", "--reason", "PROJECT_STOPPED")
    spans = p.spans()
    assert not p.opens(spans[owner, 1]) and not p.opens(spans[fork, 1])
    assert p.opens(spans[owner, 2]) and p.opens(spans[fork, 2])


def test_the_same_turns_in_another_project_stay_independent(tmp_path: Path) -> None:
    p = Profile(tmp_path / "p")
    home = tmp_path / "home"
    _session(home, "11111111-1111-4111-8111-111111111111", tmp_path / "repo",
             [*OPENING, ("u2", "user", FOLLOW, "2026-03-19T13:01:00Z")])
    _session(home, "44444444-4444-4444-8444-444444444444", tmp_path / "elsewhere", OPENING)
    run_id = p.cli("plan-run", "--root", str(home))["plan_id"]
    by_sid = {sid[:8]: cid for cid, sid in p.rows("SELECT conv_id, native_id FROM conversations")}
    here, far = by_sid["1" * 8], by_sid["4" * 8]
    p.cli("suppress", "--conv-ids", here, "--reason", "PROJECT_STOPPED")
    offered = p.offered(run_id)
    assert {t for c, t in offered if c == far} == {0, 1} and not any(c == here for c, _ in offered)
    assert p.opens(p.spans()[far, 0])


# -- an older run's pins, and a fresh private profile carried from this one ----------------
def test_an_earlier_run_and_a_carried_profile_hold_the_copies(tmp_path: Path) -> None:
    old, run_id, ids, key = archive_profile(tmp_path / "old")
    old.cli("suppress", "--evidence", f"{ids['b']}:1-1", "--reason", "BIO_CORRECTION")
    spans = old.spans()
    for name in ("a", "c1", "c2"):  # the run froze its pins before the withdrawal
        assert not old.opens(spans[ids[name], 1], run_id, key)
        assert old.opens(spans[ids[name], len(PATHS[name]) - 1], run_id, key)
    assert all(t != 1 for _c, t in old.offered(run_id))
    new = Profile(tmp_path / "new")
    zipped = tmp_path / "old" / "trial.zip"
    new.cli("import-export", str(zipped))
    (tmp_path / "new" / "sources").mkdir()
    fresh = new.cli("plan-run", "--root", str(tmp_path / "new" / "sources"))["plan_id"]
    preview = new.cli("carry-withdrawals", "--from-state", str(old.state))
    assert preview["target"]["additions"] == 1
    new.cli("carry-withdrawals", "--from-state", str(old.state), "--commit")
    assert all(t != 1 for _c, t in new.offered(fresh))
    assert len(new.rows("SELECT * FROM evidence_suppressions")) == 1  # only what was carried
