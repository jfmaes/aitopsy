"""Withdrawal precedence across runs: mandatory over wait, retained copies, long histories.

Synthetic Claude Code sessions go through the real CLI (plan-run, work claim/submit, run,
verify, replay, sync) into a local SQLite knowledge base. A synthetic transport outage
makes every write fail while withdrawals still work. Covers:

* an ordinary update queued behind a failed write, then a denial or a privacy increase:
  every earlier copy of the chain is withdrawn on the first attempt (full and scoped sync),
  and the queued ordinary withdrawals were escalated, never the reverse;
* a memory map shared by two decisions: an earlier run queued its withdrawal behind an
  ordinary update, a later run denies the other decision, and the map leaves at once
  while the unrelated note stays (the map's withdrawal is owned by both runs);
* the same mix inside one run takes the strongest precedence;
* a privacy restriction stays mandatory when a later ordinary update arrives;
* a replacement held for quality keeps the previous good copy until the retained copy
  lands;
* a single run with more than 256 successive updates keeps the original copy during an
  outage and resolves the true head.
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest

from aitopsy.board import outbox
from aitopsy.board.connection import connect
from aitopsy.errors import SinkError
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import parse_data_block
from aitopsy.sinks.sqlite_kb import SqliteKbSink

SHORT = ("Set the database connection pool timeout in src/cache.py to {} seconds before "
         "retrying failed requests during staging deployments.")
DENIAL = SHORT.replace("Set the", "Never set the").format(30)
QUOTA = ("Set the Quota00 database connection pool timeout in src/cache.py to {} seconds before "
         "retrying failed requests during staging deployments.")
OTHERS = (
    "Use the Quota01 parser in src/quota_01.py when importing the regional tax report.",
    "Use the Quota02 parser in src/quota_02.py when importing the regional tax report.",
)
DENIED_OTHER = OTHERS[0].replace("Use the", "Never use the")
_EPOCH = datetime(2026, 3, 1, 12, 0, 0)  # session n starts n minutes later: chronological
_STAMP = "%Y-%m-%dT%H:%M:%SZ"
_PICKS = {"seconds": "src/cache.py", "Quota01": "src/quota_01.py",
          "Quota02": "src/quota_02.py"}


def _cli(root: Path) -> gd.Cli:
    return gd.pull_cli(root, sink={"kind": "sqlite", "destination": str(root / "kb.sqlite"),
                                   "options": {"accept_private": True}})


def _session(root: Path, folder: str, n: int, text: str, *, project: str = "alpha") -> Path:
    workspace = root / project
    workspace.mkdir(parents=True, exist_ok=True)
    sid = f"00000000-0000-4000-8000-{n:012d}"
    log = root / folder / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True, exist_ok=True)
    turns = [("user", text), ("assistant", f"I will read the import instructions for step {n}.")]
    rows = [{"type": role, "uuid": f"case-{n}-{i}", "sessionId": sid, "cwd": str(workspace),
             "message": {"role": role, "content": body},
             "timestamp": (_EPOCH + timedelta(minutes=n, seconds=i)).strftime(_STAMP)}
            for i, (role, body) in enumerate(turns)]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return root / folder


def _submit_all(cli: gd.Cli, plan_id: str, *, lanes: dict[str, str] | None = None,
                gists: bool = False) -> None:
    """Honest pull worker: each unit quotes the user's first sentence verbatim."""
    while True:
        lease = cli("work", "claim", "--worker", "precedence", "--run", plan_id)["lease"]
        if not lease:
            return
        disps = []
        for unit in parse_data_block(lease["messages"][1]["content"])["units"]:
            texts = {t["turn"]: t["text"] for t in unit["turns"]}
            quote = next(t for t in texts.values() if "parser" in t or "seconds" in t)
            quote = quote.split(" Ticket ")[0]
            key = next(k for k in _PICKS if k in quote)
            tail = texts[unit["tail_challenge"]["turn"]]
            cand: dict[str, Any] = {"kind": "knowledge_doc", "claim": quote, "quote": quote,
                                    "anchors": [_PICKS[key]], "bucket": "general_dev"}
            for needle, lane in (lanes or {}).items():
                if needle in quote:
                    cand["recommended_lane"] = lane
            episode: dict[str, Any] = {"turn_start": unit["turn_start"],
                                       "turn_end": unit["turn_end"],
                                       "intent": "Review configuration", "outcome": "unknown",
                                       "bucket": "general_dev"}
            if gists:
                episode["gist"] = quote
            disps.append({
                "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
                "tail_receipt": {"turn": unit["tail_challenge"]["turn"],
                                 "first_words": " ".join(tail.split()[:8])},
                "episodes": [episode], "candidates": [cand]})
        sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": disps}
        assert cli("work", "submit", lease["lease_id"],
                   cli.write_json(f"{lease['pack_id']}.json", sub))["accepted"]


def _run(cli: gd.Cli, folder: Path, **kw: Any) -> str:
    plan = cli("plan-run", "--root", str(folder))
    _submit_all(cli, plan["plan_id"], **kw)
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED", run["verify"]["violations"]
    return str(plan["plan_id"])


def _docs(root: Path, kind: str | None = None) -> list[str]:
    path = root / "kb.sqlite"
    if not path.exists():
        return []
    with contextlib.closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as kb:
        return [str(b) for k, b in kb.execute("SELECT kind, body FROM documents")
                if kind is None or k == kind]


def _board(cli: gd.Cli) -> sqlite3.Connection:
    return connect(resolve_paths(state_dir=cli.state_dir, config=cli.config).board_path)


def _sync(cli: gd.Cli, *args: str) -> dict[str, Any]:
    _code, payload = cli.raw("sync", *args)
    return payload.get("data", payload)


def _outage(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(self: SqliteKbSink, delivery_key: str, document: dict[str, Any],
             **_kw: Any) -> Any:
        raise SinkError("synthetic transport outage")

    monkeypatch.setattr(SqliteKbSink, "upsert", fail)


def _links(cli: gd.Cli) -> list[tuple[str, str, str, str]]:
    with contextlib.closing(_board(cli)) as conn:
        return [tuple(map(str, r)) for r in conn.execute(
            "SELECT s.run_id, s.mode, a.kind, o.state FROM outbox_successors s "
            "JOIN sink_outbox o ON o.outbox_id = s.outbox_id "
            "JOIN artifacts a ON a.artifact_id = o.artifact_id ORDER BY s.outbox_id")]


def _all_verified(cli: gd.Cli, *runs: str) -> bool:
    return all(cli.raw("verify", "--run", r, "--level", "all")[0] == 0 for r in runs) and bool(
        cli("replay", "--verify")["ok"])


@pytest.mark.parametrize(("cause", "scoped"), [("denial", True), ("privacy", True),
                                               ("denial", False), ("privacy", False)])
def test_mandatory_cause_escalates_queued_ordinary_withdrawals(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cause: str, scoped: bool) -> None:
    cli = _cli(tmp_path)
    first = _run(cli, _session(tmp_path, "f1", 1, SHORT.format(30)))
    assert _sync(cli)["ok"] and any(SHORT.format(30) in b for b in _docs(tmp_path))
    hops = [_run(cli, _session(tmp_path, f"f{n}", n, SHORT.format(29 + n))) for n in (2, 3)]
    notes = [m for _r, m, k, _s in _links(cli) if k == "knowledge_doc"]
    assert notes == ["WAIT", "WAIT"]  # ordinary updates, still queued
    latest = DENIAL if cause == "denial" else SHORT.format(60)
    last = _run(cli, _session(tmp_path, "f4", 4, latest),
                lanes={"60 seconds": "private"} if cause == "privacy" else None)
    links = [link for link in _links(cli) if link[2] == "knowledge_doc"]
    assert [m for _r, m, _k, _s in links] == ["IMMEDIATE"] * 3  # escalated, nothing waits
    assert [r for r, _m, _k, _s in links] == [*hops, last]  # each keeps the run that queued it
    with monkeypatch.context() as patch:
        _outage(patch)
        attempt = _sync(cli, *(["--run", last] if scoped else []))
    assert attempt["ok"] is False and attempt["failed"] >= 1
    assert _docs(tmp_path) == []  # no earlier copy waits behind the failed write
    retry = _sync(cli, "--retry", *(["--run", last] if scoped else []))
    assert retry["ok"]
    docs = _docs(tmp_path)
    assert len(docs) == 1 and latest in docs[0] and SHORT.format(30) not in docs[0]
    assert _all_verified(cli, first, *hops, last)


def _quota_run(cli: gd.Cli, root: Path) -> str:
    folder = "fixture"
    _session(root, folder, 1, QUOTA.format(30))
    for n, text in enumerate(OTHERS, 2):
        _session(root, folder, n, text)
    run = _run(cli, root / folder, gists=True)
    assert _sync(cli, "--run", run)["ok"]
    maps = _docs(root, "memory_map")
    assert maps and all(QUOTA.format(30) in m and OTHERS[0] in m for m in maps)
    return run


@pytest.mark.parametrize("scoped", [True, False])
def test_shared_summary_leaves_at_once_when_a_second_decision_is_denied(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, scoped: bool) -> None:
    cli = _cli(tmp_path)
    first = _quota_run(cli, tmp_path)
    update = _run(cli, _session(tmp_path, "f9", 9, QUOTA.format(60)))  # queued, not synced
    assert ("WAIT", "memory_map") in {(m, k) for _r, m, k, _s in _links(cli)}
    denial = _run(cli, _session(tmp_path, "f10", 10, DENIED_OTHER))
    with contextlib.closing(_board(cli)) as conn:
        (oid, run_id, mode, cause) = conn.execute(
            "SELECT s.outbox_id, s.run_id, s.mode, d.statement FROM outbox_successors s "
            "JOIN sink_outbox o ON o.outbox_id = s.outbox_id JOIN artifacts a "
            "ON a.artifact_id = o.artifact_id JOIN decision_records d "
            "ON d.decision_id = s.decision_id WHERE a.kind = 'memory_map'").fetchone()
        owners = (oid in outbox.run_scope(conn, update), oid in outbox.run_scope(conn, denial))
    assert (run_id, mode, cause) == (update, "IMMEDIATE", OTHERS[0])
    assert owners == (True, True)  # both runs carry the summary's withdrawal
    with monkeypatch.context() as patch:
        _outage(patch)
        attempt = _sync(cli, *(["--run", denial] if scoped else []))
    assert attempt["ok"] is False
    live = _docs(tmp_path)
    assert not [b for b in live if OTHERS[0] in b]  # the denied fact is gone everywhere
    assert any(OTHERS[1] in b for b in _docs(tmp_path, "knowledge_doc"))  # unrelated stays
    assert _sync(cli, "--retry")["ok"]
    final = _docs(tmp_path)
    assert any(DENIED_OTHER in b for b in final) and not [b for b in final if OTHERS[0] in b]
    assert _all_verified(cli, first, update, denial)  # I16 proof of the withdrawn summary


def test_mixed_causes_in_one_run_take_the_strongest_precedence(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = _cli(tmp_path)
    first = _quota_run(cli, tmp_path)
    _session(tmp_path, "mixed", 9, QUOTA.format(60))  # ordinary update of one fact
    _session(tmp_path, "mixed", 10, DENIED_OTHER)  # denial of another fact of the summary
    run = _run(cli, tmp_path / "mixed")
    modes = {(k, m) for _r, m, k, _s in _links(cli)}
    assert ("memory_map", "IMMEDIATE") in modes and ("memory_map", "WAIT") not in modes
    with monkeypatch.context() as patch:
        _outage(patch)
        assert _sync(cli, "--run", run)["ok"] is False
    assert not _docs(tmp_path, "memory_map")
    assert any(QUOTA.format(30) in b for b in _docs(tmp_path, "knowledge_doc"))  # still waits
    assert _sync(cli, "--retry")["ok"]
    assert _all_verified(cli, first, run)


def test_privacy_restriction_is_never_downgraded_by_a_later_ordinary_update(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = _cli(tmp_path)
    _run(cli, _session(tmp_path, "f1", 1, SHORT.format(30)))
    assert _sync(cli)["ok"]
    private = _run(cli, _session(tmp_path, "f2", 2, SHORT.format(60)),
                   lanes={"60 seconds": "private"})
    later = _run(cli, _session(tmp_path, "f3", 3, SHORT.format(90)))
    links = _links(cli)
    assert links[0][:2] == (private, "IMMEDIATE")  # the permissive copy: still mandatory
    with monkeypatch.context() as patch:
        _outage(patch)
        assert _sync(cli, "--run", later)["ok"] is False
    assert not [b for b in _docs(tmp_path) if SHORT.format(30) in b]
    assert _sync(cli, "--retry")["ok"]
    with contextlib.closing(_board(cli)) as conn:
        assert conn.execute("SELECT mode FROM outbox_successors ORDER BY outbox_id"
                            ).fetchone()[0] == "IMMEDIATE"


def test_quality_hold_keeps_the_retained_copy_until_it_lands(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from aitopsy.pipeline import compile as comp

    cli = _cli(tmp_path)
    _run(cli, _session(tmp_path, "f1", 1, SHORT.format(30)))
    assert _sync(cli)["ok"]
    _run(cli, _session(tmp_path, "f2", 2, SHORT.format(60)))  # queued, not synced
    real = comp.grounded_statement
    monkeypatch.setattr(comp, "grounded_statement",
                        lambda text, spans: "90 seconds" not in text and real(text, spans))
    held = _run(cli, _session(tmp_path, "f3", 3, SHORT.format(90)))
    with contextlib.closing(_board(cli)) as conn:
        outcomes = dict(conn.execute("SELECT outcome, reason FROM decision_outcomes "
                                     "WHERE run_id = ?", (held,)).fetchall())
    assert outcomes == {"HELD": "held_grounding", "RETAINED": "awaiting_replacement"}
    with monkeypatch.context() as patch:
        _outage(patch)
        attempt = _sync(cli)
    assert attempt["ok"] is False and attempt["awaiting_replacement"] == 1
    assert [b for b in _docs(tmp_path) if SHORT.format(30) in b]  # never zero live copies
    assert _sync(cli, "--retry")["ok"]
    docs = _docs(tmp_path, "knowledge_doc")
    assert len(docs) == 1 and SHORT.format(60) in docs[0]  # the retained good copy


def test_long_single_run_history_keeps_the_original_during_an_outage(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cli = _cli(tmp_path)
    _run(cli, _session(tmp_path, "f1", 1, SHORT.format(30)))
    assert _sync(cli)["ok"]
    count = 260  # beyond the former 256-hop cutoff
    for i in range(count):
        _session(tmp_path, "batch", 100 + i, SHORT.format(31 + i) + f" Ticket {i} is ready.")
    run = _run(cli, tmp_path / "batch")
    with contextlib.closing(_board(cli)) as conn:
        first, project = conn.execute(
            "SELECT new_id, project_key FROM project_folds WHERE op_kind = 'ADD_DECISION' "
            "ORDER BY seq").fetchone()
        (head,) = conn.execute("SELECT decision_id FROM decision_records "
                               "WHERE status = 'ACTIVE'").fetchone()
        links = conn.execute("SELECT successor_id, mode FROM outbox_successors "
                             "WHERE decision_id = ?", (first,)).fetchall()
        from aitopsy.pipeline.compile import _chain_back

        assert outbox.chain_head(conn, first) == head
        assert len(_chain_back(conn, project, head)) == count + 1
    assert links and all(tuple(r) == (head, "WAIT") for r in links)
    with monkeypatch.context() as patch:
        _outage(patch)
        assert _sync(cli, "--run", run)["ok"] is False
    docs = _docs(tmp_path, "knowledge_doc")
    assert len(docs) == 1 and SHORT.format(30) in docs[0]  # no false immediate withdrawal
    assert _sync(cli, "--run", run, "--retry")["ok"]
    docs = _docs(tmp_path, "knowledge_doc")
    assert len(docs) == 1 and SHORT.format(30 + count) in docs[0]
    assert _all_verified(cli, run)
