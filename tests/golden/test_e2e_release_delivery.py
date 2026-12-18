"""Release delivery: one current document per active decision across runs, faults and scopes.

Synthetic transcripts go through the real CLI (plan-run, work claim/submit, run, verify,
sync) into an in-process HTTP sink double with fault injection. Covers ordinary updates,
a failed replacement and its retry (sequential and parallel delivery), scoped sync of a
multi-hop chain next to unrelated pending work, withdrawals that must never wait, a held
replacement, privacy escalation and the durable outcome ledger (``I17``).
"""

from __future__ import annotations

import contextlib
import json
import sqlite3
from pathlib import Path
from typing import Any

import golden_driver as gd
import pytest
from fake_sink_server import FakeRemote, FakeSinkServer

from aitopsy.board.connection import connect
from aitopsy.board.objects import ObjectStore
from aitopsy.config import load_config
from aitopsy.paths import resolve_paths
from aitopsy.pipeline import parse_data_block
from aitopsy.sinks.routing import resolve_routes
from aitopsy.sinks.sync_engine import sync_outbox

FACT = ("Set database connection pool timeout inside src/cache.py to {} seconds before "
        "retrying failed requests during automated staging deployments under load.")
OTHER = "Rotate event journals in src/buffer.py after every successful nightly export run."


def _cli(tmp_path: Path, server: FakeSinkServer, *, slots: int = 1) -> gd.Cli:
    return gd.pull_cli(
        tmp_path, sink={"kind": "external_http", "destination": server.url},
        inference={"mode": "work_pull", "worker_lane": "local_only", "standard_slots": slots})


def _feed(cli: gd.Cli, root: Path, n: int, message: str, *, project: str = "alpha",
          lane: str | None = None) -> str:
    """One synthetic session -> plan -> honest map submission -> completed run id."""
    workspace = root / project
    workspace.mkdir(parents=True, exist_ok=True)
    sid = f"00000000-0000-4000-8000-{n:012d}"
    log = root / f"feed{n}" / ".claude" / "projects" / "-repo" / f"{sid}.jsonl"
    log.parent.mkdir(parents=True)
    turns = [("user", message), ("assistant", f"I will check the configuration for step {n}.")]
    rows = [{"type": role, "uuid": f"case-{n}-{i}", "sessionId": sid, "cwd": str(workspace),
             "message": {"role": role, "content": text},
             "timestamp": f"2026-03-{n:02d}T12:0{i}:00Z"} for i, (role, text) in enumerate(turns)]
    log.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    plan = cli("plan-run", "--root", str(log.parents[3]))
    lease = cli("work", "claim", "--worker", "release-worker")["lease"]
    (unit,) = parse_data_block(lease["messages"][1]["content"])["units"]
    turn = unit["tail_challenge"]["turn"]
    tail = next(r["text"] for r in unit["turns"] if r["turn"] == turn)
    cand: dict[str, Any] = {"kind": "knowledge_doc", "claim": message, "quote": message,
                            "anchors": ["src/cache.py" if "cache" in message else
                                        "src/buffer.py"], "bucket": "general_dev"}
    if lane:
        cand["recommended_lane"] = lane
    sub = {"schema": "map.v1", "pack_id": lease["pack_id"], "dispositions": [{
        "unit": unit["unit"], "state": "MAPPED_SIGNAL", "knowledge_verdict": "SIGNAL",
        "tail_receipt": {"turn": turn, "first_words": " ".join(tail.split()[:8])},
        "episodes": [{"turn_start": unit["turn_start"], "turn_end": unit["turn_end"],
                      "intent": "Configure the cache", "outcome": "resolved"}],
        "candidates": [cand]}]}
    assert cli("work", "submit", lease["lease_id"], cli.write_json(f"feed{n}.json", sub))[
        "accepted"]
    run = cli("run", "--plan", plan["plan_id"])
    assert run["status"] == "COMPLETED", run["verify"]["violations"]
    assert run["verify"]["invariants"]["I17"]["ok"]
    return str(plan["plan_id"])


def _remote_texts(server: FakeSinkServer) -> list[str]:
    with server.remote.lock:
        return sorted(str(d["document"].get("body") or "") for d in server.remote.docs.values())


def _holds(server: FakeSinkServer, *values: int) -> bool:
    texts = _remote_texts(server)
    return len(texts) == len(values) and all(
        any(FACT.format(v) in t for t in texts) for v in values)


def _board(cli: gd.Cli) -> sqlite3.Connection:
    conn = sqlite3.connect(f"file:{cli.state_dir / 'blackboard.sqlite'}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def _sync(cli: gd.Cli, *args: str) -> dict[str, Any]:
    code, payload = cli.raw("sync", *args)
    data = payload.get("data", payload)
    return {**data, "exit": code}


@pytest.mark.parametrize("scoped", [False, True])
def test_failed_replacement_keeps_the_previous_copy_until_retry(
    tmp_path: Path, scoped: bool,
) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path, server)
        first = _feed(cli, tmp_path, 1, FACT.format(30))
        assert _sync(cli, *(["--run", first] if scoped else []))["ok"]
        assert _holds(server, 30)
        second = _feed(cli, tmp_path, 2, FACT.format(60))
        server.remote.fail_puts = 1
        attempt = _sync(cli, *(["--run", second] if scoped else []))
        assert attempt["failed"] == 1 and not attempt["ok"]
        assert attempt["awaiting_replacement"] == 1
        assert _holds(server, 30)  # the only previous copy survives the failed replacement
        retry = _sync(cli, "--retry", *(["--run", second] if scoped else []))
        assert retry["ok"] and retry["committed"] == 1 and retry["retracted"] == 1
        assert _holds(server, 60)
        assert cli("verify", "--level", "all")["ok"]
        assert cli("replay", "--verify")["ok"]


def test_parallel_delivery_orders_replacement_before_withdrawal(tmp_path: Path) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path, server, slots=4)
        _feed(cli, tmp_path, 1, FACT.format(30))
        assert _sync(cli)["ok"]
        _feed(cli, tmp_path, 2, FACT.format(60))
        _feed(cli, tmp_path, 3, OTHER)
        paths = resolve_paths(state_dir=cli.state_dir, config=cli.config)
        config = load_config(cli.config)
        routes = resolve_routes(config, paths)
        for route in routes:
            route.sink.thread_safe_http = True  # drain unrelated keys concurrently
        with contextlib.closing(connect(paths.board_path)) as conn:
            server.remote.fail_puts = 2  # both concurrent upserts fail, in any order
            failed = sync_outbox(conn, paths, config, sinks=routes)
            assert failed["failed"] == 2 and failed["awaiting_replacement"] == 1
            assert not failed["ok"]
            assert any(FACT.format(30) in t for t in _remote_texts(server))
            done = sync_outbox(conn, paths, config, sinks=routes, retry_failed=True)
            assert done["ok"] and done["awaiting_replacement"] == 0
        texts = _remote_texts(server)
        assert len(texts) == 2 and any(FACT.format(60) in t for t in texts)
        assert not any(FACT.format(30) in t for t in texts)


def test_scoped_sync_clears_a_multi_hop_chain_and_leaves_unrelated_work(tmp_path: Path) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path, server)
        _feed(cli, tmp_path, 1, FACT.format(30))
        assert _sync(cli)["ok"]
        _feed(cli, tmp_path, 2, OTHER, project="beta")
        _feed(cli, tmp_path, 3, FACT.format(60))
        last = _feed(cli, tmp_path, 4, FACT.format(90))
        scoped = _sync(cli, "--run", last)
        assert scoped["ok"] and _holds(server, 90)
        with contextlib.closing(_board(cli)) as conn:
            pending = conn.execute(
                "SELECT COUNT(*) FROM sink_outbox o JOIN artifacts a USING (artifact_id) "
                "WHERE a.title LIKE '%journals%' AND o.state = 'PENDING'").fetchone()[0]
        assert pending == 1  # the unrelated project's delivery was not touched
        full = _sync(cli)
        assert full["ok"] and len(_remote_texts(server)) == 2
        assert cli("verify", "--level", "all")["ok"]


def test_suppression_and_denial_withdraw_without_waiting(tmp_path: Path) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path, server)
        _feed(cli, tmp_path, 1, FACT.format(30))
        assert _sync(cli)["ok"]
        _feed(cli, tmp_path, 2, FACT.format(60))
        with contextlib.closing(_board(cli)) as conn:
            (old,) = conn.execute(
                "SELECT artifact_id FROM artifacts WHERE status = 'RETRACTED'").fetchone()
        cli("suppress", "--ids", old, "--reason", "OPERATOR_RETRACT")
        server.remote.fail_puts = 5
        result = _sync(cli)
        assert result["retracted"] == 1 and result["failed"] == 1
        assert _remote_texts(server) == []  # the suppressed copy never waits for a replacement

    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path / "denial", server)
        rule = "Always enable the local cache in src/cache.py before loading the first module."
        _feed(cli, tmp_path / "denial", 1, rule)
        assert _sync(cli)["ok"]
        _feed(cli, tmp_path / "denial", 2, rule.replace("Always", "Never"))
        with contextlib.closing(_board(cli)) as conn:
            modes = [r[0] for r in conn.execute("SELECT mode FROM outbox_successors")]
        assert modes == ["IMMEDIATE"]
        server.remote.fail_puts = 5
        _sync(cli)
        assert _remote_texts(server) == []  # a denied statement is withdrawn at once


def test_held_replacement_retains_the_previous_copy(tmp_path: Path,
                                                   monkeypatch: pytest.MonkeyPatch) -> None:
    from aitopsy.pipeline import compile as comp

    real = comp.grounded_statement
    monkeypatch.setattr(comp, "grounded_statement",
                        lambda text, spans: "60 seconds" not in text and real(text, spans))
    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path, server)
        _feed(cli, tmp_path, 1, FACT.format(30))
        assert _sync(cli)["ok"]
        second = _feed(cli, tmp_path, 2, FACT.format(60))
        with contextlib.closing(_board(cli)) as conn:
            rows = {r["outcome"]: r["reason"] for r in conn.execute(
                "SELECT outcome, reason FROM decision_outcomes WHERE run_id = ?", (second,))}
        assert rows == {"HELD": "held_grounding", "RETAINED": "awaiting_replacement"}
        assert _sync(cli)["ok"] and _holds(server, 30)  # never zero live knowledge
        _feed(cli, tmp_path, 3, FACT.format(90))
        assert _sync(cli)["ok"] and _holds(server, 90)


def test_privacy_escalation_withdraws_the_permissive_copy_at_once(tmp_path: Path) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path, server)
        _feed(cli, tmp_path, 1, FACT.format(30))
        assert _sync(cli)["ok"]
        second = _feed(cli, tmp_path, 2, FACT.format(60), lane="private")
        with contextlib.closing(_board(cli)) as conn:
            held = conn.execute("SELECT outcome, reason FROM decision_outcomes WHERE run_id = ? "
                                "AND outcome = 'HELD'", (second,)).fetchone()
            modes = [r[0] for r in conn.execute("SELECT mode FROM outbox_successors")]
        assert tuple(held) == ("HELD", "held_private") and modes == ["IMMEDIATE"]
        _sync(cli)
        assert _remote_texts(server) == []


def test_stricter_replacement_withdraws_even_when_same_route_is_down(tmp_path: Path) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = gd.pull_cli(
            tmp_path, privacy={"private_backend": "http://127.0.0.1:9/v1"},
            sink={"kind": "external_http", "destination": server.url,
                  "options": {"accept_private": True}},
        )
        _feed(cli, tmp_path, 1, FACT.format(30))
        assert _sync(cli)["ok"] and _holds(server, 30)
        run = _feed(cli, tmp_path, 2, FACT.format(60), lane="private")
        server.remote.fail_puts = 1
        failed = _sync(cli, "--run", run)
        assert failed["failed"] == 1 and not failed["ok"]
        assert failed["retracted"] == 1 and not _remote_texts(server)
        assert _sync(cli, "--run", run, "--retry")["ok"] and _holds(server, 60)


def test_outcome_gaps_fail_new_runs_only(tmp_path: Path) -> None:
    with FakeSinkServer(FakeRemote()) as server:
        cli = _cli(tmp_path, server)
        run = _feed(cli, tmp_path, 1, FACT.format(30))
        _feed(cli, tmp_path, 2, FACT.format(30), project="beta")  # unrelated project: delivered
        assert _sync(cli)["ok"] and len(_remote_texts(server)) == 2
        board_path = cli.state_dir / "blackboard.sqlite"
        with contextlib.closing(sqlite3.connect(board_path)) as conn:
            conn.execute("DELETE FROM decision_outcomes WHERE run_id = ?", (run,))
            conn.commit()
        failed = cli("verify", "--run", run, "--level", "all", expect=4)
        assert "I17" in json.dumps(failed)
        with contextlib.closing(sqlite3.connect(board_path)) as conn:
            plan = json.loads(conn.execute("SELECT plan_json FROM runs WHERE run_id = ?",
                                           (run,)).fetchone()[0])
            plan.pop("outcome_policy")
            conn.execute("UPDATE runs SET plan_json = ? WHERE run_id = ?",
                         (json.dumps(plan), run))
            conn.commit()
        assert cli("verify", "--run", run, "--level", "all")["ok"]  # historical: reported only


@pytest.mark.parametrize("change", ["version", "heading", "evidence"])
def test_delivery_proof_must_match_the_actual_document(tmp_path: Path, change: str) -> None:
    cli = gd.pull_cli(tmp_path, sink={"kind": "sqlite", "destination": str(tmp_path / "kb.db")})
    run = _feed(cli, tmp_path, 1, FACT.format(30))
    assert _sync(cli)["ok"] and cli("verify", "--run", run, "--level", "all")["ok"]
    paths = resolve_paths(state_dir=cli.state_dir)
    with contextlib.closing(connect(paths.board_path)) as conn:
        objects = ObjectStore(conn, paths.objects_dir)
        title, digest, version = conn.execute(
            "SELECT title, body_hash, version FROM artifacts WHERE kind='knowledge_doc'"
        ).fetchone()
        body = objects.get_text(digest)
        if change == "version":
            version += 1
        elif change == "heading":
            new_title = title.replace("30 seconds", "60 seconds")
            assert new_title != title
            body, title = body.replace(title, new_title, 1), new_title
        else:
            start, separator, proof = body.partition("## Evidence")
            assert FACT.format(30) in proof
            body = start + separator + proof.replace(FACT.format(30), FACT.format(60))
        conn.execute("UPDATE artifacts SET title=?, body_hash=?, version=?",
                     (title, objects.put_text(body, kind="artifact"), version))
        conn.commit()
    failed = cli("verify", "--run", run, "--level", "all", expect=4)
    assert "I17" in json.dumps(failed)
